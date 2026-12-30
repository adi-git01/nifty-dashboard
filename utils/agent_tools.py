"""
Shared Deterministic Dashboard Tool Layer (`utils/agent_tools.py`)
==================================================================
Single source of truth for strictly read-only, deterministic market & portfolio
tools consumed by BOTH:
  1. Remote / Local MCP Server (`mcp_server.py` via FastMCP)
  2. Built-in Streamlit Desk AI Chat (`views/ask_ai.py` via OpenAI tool-calling)

All loaders use (path, mtime)-keyed caching so the VM MCP server picks up fresh
EOD data immediately after `git pull --ff-only` with zero restart.
"""
from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.nifty1000_list import SUB_INDUSTRY_MAP

FINANCIAL_INDS = {
    "Banks", "Banks_Core", "Finance", "Insurance",
    "Capital Markets", "Financial Technology (Fintech)", "MFI_Microfinance",
}

JOURNAL_REASON_CODES: Tuple[str, ...] = (
    "PILOT", "CONFIRM", "PYRAMID", "REENTRY",
    "X-STOP", "X-THESIS", "X-TIME", "X-SECTOR", "X-MACRO",
    "TRIM-T1", "TRIM-T2", "TRIM-VAL", "TRAIL-EXIT",
    "OVERRIDE", "ERR",
)
_JOURNAL_REASON_SET = set(JOURNAL_REASON_CODES)
_HARD_SURV_TOKENS = ("GSM", "ESM", "STAGE IV", "STAGE 4", "T2T")
_BROKEN_FX_STATES = {"VETO", "FADE", "BEAR anchor"}

_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _sanitize(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN/Inf into strict RFC-8259 JSON types."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)[:10]
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def _norm_sym(sym: str) -> str:
    return str(sym or "").strip().upper().replace(".NS", "").replace(".BO", "")


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return -1.0


def _load_json_cached(path: str) -> Optional[dict]:
    mt = _mtime(path)
    if mt < 0:
        return None
    key = f"json:{os.path.abspath(path)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        _CACHE[key] = (mt, data)
        return data
    except Exception:
        return None


def _load_csv_cached(path: str) -> pd.DataFrame:
    mt = _mtime(path)
    if mt < 0:
        return pd.DataFrame()
    key = f"csv:{os.path.abspath(path)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        df = pd.read_csv(path)
        _CACHE[key] = (mt, df)
        return df
    except Exception:
        return pd.DataFrame()


def _latest_master_path(root: str = ".") -> Optional[str]:
    paths = sorted(glob.glob(os.path.join(root, "data", "cache", "market_master_*.parquet")))
    return paths[-1] if paths else None


def _load_master_cached(root: str = ".") -> Tuple[pd.DataFrame, str]:
    p = _latest_master_path(root)
    if not p:
        return pd.DataFrame(), ""
    mt = _mtime(p)
    key = f"master:{os.path.abspath(root)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == (os.path.abspath(p), mt):
        return hit[1]
    try:
        df = pd.read_parquet(p)
        if "extended" in df.columns:
            df = df[df["extended"].ne(True)].copy()
        df = df.drop_duplicates("ticker", keep="last").copy()
        df["_sym"] = df["ticker"].astype(str).str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False).str.upper()
        df["_industry"] = df["ticker"].map(SUB_INDUSTRY_MAP).fillna(df.get("sector_granular", "Unknown")).fillna("Unknown")

        px = pd.to_numeric(df.get("currentPrice", df.get("price")), errors="coerce")
        d50 = pd.to_numeric(df.get("fiftyDayAverage"), errors="coerce")
        d200 = pd.to_numeric(df.get("twoHundredDayAverage"), errors="coerce")
        hi52 = pd.to_numeric(df.get("fiftyTwoWeekHigh"), errors="coerce")

        df["_px"] = px
        df["_d50"] = d50
        df["_d200"] = d200
        df["_dist_50dma"] = np.where((d50 > 0) & px.notna(), (px / d50 - 1.0) * 100.0, np.nan)
        df["_dist_200dma"] = np.where((d200 > 0) & px.notna(), (px / d200 - 1.0) * 100.0, np.nan)
        df["_dist_52wh"] = np.where((hi52 > 0) & px.notna(), (px / hi52 - 1.0) * 100.0, np.nan)

        # Infer Weinstein Stage 1-4 from simba_stage or DMA stack fallback
        # Guard: never call Stage 2 when close <= 200-DMA or 50-DMA <= 200-DMA, and never tag young IPOs (NaN 200-DMA) as Stage 3 Top
        st_raw = pd.to_numeric(df.get("simba_stage"), errors="coerce") if "simba_stage" in df.columns else pd.Series(np.nan, index=df.index)
        has_200 = d200.notna() & (d200 > 0) & px.notna()
        inferred = np.where(
            ~has_200, 0,
            np.where(
                (px > d200) & (d50 > d200), 2,
                np.where((px < d200) & (d50 < d200), 4,
                         np.where((px >= d200) & (d50 <= d200), 1, 3))
            )
        )
        raw_stage = np.where(st_raw.isin([1, 2, 3, 4]), st_raw, inferred).astype(int)
        # Enforce Stage-2 trend integrity: if simba_stage==2 (150D slope) disagrees with 200-DMA stack, use DMA stack
        bad_s2 = (raw_stage == 2) & has_200 & ((px <= d200) | (d50 <= d200))
        df["_stage"] = np.where(bad_s2, inferred, raw_stage).astype(int)

        bar_dt = str(df["bar_date"].dropna().iloc[0])[:10] if ("bar_date" in df.columns and df["bar_date"].notna().any()) else os.path.basename(p)[14:24].replace("_", "-")
        val = (df, bar_dt)
        _CACHE[key] = ((os.path.abspath(p), mt), val)
        return val
    except Exception:
        return pd.DataFrame(), ""


def _load_pit_funda_cached(root: str = ".", as_of: Optional[str] = None) -> pd.DataFrame:
    p1 = os.path.join(root, "data", "fundamentals_annual.csv")
    p2 = os.path.join(root, "data", "fundamentals_annual_extra.csv")
    sig = (_mtime(p1), _mtime(p2), as_of or "")
    key = f"pit_funda:{os.path.abspath(root)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == sig:
        return hit[1]
    try:
        from utils import tf_max_alpha as tfm
        dt = pd.Timestamp(as_of) if as_of else pd.Timestamp.today().normalize()
        fdf = tfm.load_pit_annual_fundamentals(root=root, as_of=dt)
        _CACHE[key] = (sig, fdf)
        return fdf
    except Exception:
        return pd.DataFrame()


def _is_hard_surv_tf(flag: str) -> bool:
    """Mirror tf_max_alpha.py hard surveillance block (GSM / ESM / ASM Stage IV / T2T)."""
    if not flag:
        return False
    u = str(flag).upper()
    return any(tok in u for tok in _HARD_SURV_TOKENS)


def _load_canonical_cycle_pulse(root: str = ".") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load the single canonical V3-Cycle sub-industry pulse (CSV + snapshot reconciliation)."""
    cp_p = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    tf_p = os.path.join(root, "data", "tf_max_alpha_snapshot.json")
    v3c_p = os.path.join(root, "data", "v3_cycle_snapshot.json")
    sig = (_mtime(cp_p), _mtime(tf_p), _mtime(v3c_p))
    ckey = f"canon_pulse:{os.path.abspath(root)}"
    hit = _CACHE.get(ckey)
    if hit and hit[0] == sig:
        return hit[1]

    cp_df = _load_csv_cached(cp_p)
    tf_snap = _load_json_cached(tf_p) or {}
    v3c_snap = _load_json_cached(v3c_p) or {}
    v3c_ms = v3c_snap.get("market_state") or {}

    if cp_df.empty:
        meta = {
            "as_of": tf_snap.get("as_of") or v3c_snap.get("as_of") or "",
            "throttle_pct": tf_snap.get("g4c_throttle_pct", v3c_ms.get("throttle_pct")),
            "regime": tf_snap.get("g4c_regime", v3c_ms.get("regime")),
            "rot_6m": tf_snap.get("g4c_rot_6m", v3c_ms.get("rot_6m")),
            "pulse_source": "snapshot_only",
        }
        res = (pd.DataFrame(), meta)
        _CACHE[ckey] = (sig, res)
        return res

    work = cp_df.copy()
    pulse_source = (
        str(work["pulse_source"].dropna().iloc[0])
        if "pulse_source" in work.columns and work["pulse_source"].notna().any()
        else "broad_master_legacy"
    )
    as_of = str(work["as_of"].dropna().iloc[0])[:10] if "as_of" in work.columns and work["as_of"].notna().any() else ""
    csv_thr = float(pd.to_numeric(work["throttle_pct"], errors="coerce").dropna().iloc[0]) if "throttle_pct" in work.columns and work["throttle_pct"].notna().any() else None
    csv_reg = str(work["mkt_regime"].dropna().iloc[0]) if "mkt_regime" in work.columns and work["mkt_regime"].notna().any() else None
    csv_rot = int(pd.to_numeric(work["rot_6m"], errors="coerce").dropna().iloc[0]) if "rot_6m" in work.columns and work["rot_6m"].notna().any() else None

    # Reconcile legacy broad-universe CSV against canonical model snapshots if an older CSV is present
    if pulse_source != "canonical_liquid_eq_pit" and v3c_snap.get("top_sectors"):
        top_map = {str(x["industry"]): x for x in (v3c_snap.get("top_sectors") or []) if x.get("industry")}
        active_set = set(v3c_snap.get("active_sectors") or [])
        for idx, r in work.iterrows():
            ind = str(r.get("industry", ""))
            if ind in top_map:
                trec = top_map[ind]
                work.at[idx, "v3_state"] = trec.get("state", "CLEAN_STAGE2")
                work.at[idx, "v3_rank"] = trec.get("rank")
                if trec.get("ew4") is not None:
                    work.at[idx, "v3_ew4_score"] = trec.get("ew4")
                if trec.get("b50") is not None:
                    work.at[idx, "b50"] = trec.get("b50")
                if trec.get("b200") is not None:
                    work.at[idx, "b200"] = trec.get("b200")
            elif ind in active_set and str(r.get("v3_state")) == "HARD_EXIT":
                work.at[idx, "v3_state"] = "CLEAN_STAGE2"
        if tf_snap.get("g4c_throttle_pct") is not None:
            csv_thr = float(tf_snap["g4c_throttle_pct"])
            work["throttle_pct"] = csv_thr
        if tf_snap.get("g4c_regime"):
            csv_reg = str(tf_snap["g4c_regime"])
            work["mkt_regime"] = csv_reg
        if tf_snap.get("g4c_rot_6m") is not None:
            csv_rot = int(tf_snap["g4c_rot_6m"])
            work["rot_6m"] = csv_rot
        pulse_source = "reconciled_with_canonical_snapshots"

    meta = {
        "as_of": as_of or tf_snap.get("as_of") or v3c_snap.get("as_of") or "",
        "throttle_pct": csv_thr if csv_thr is not None else tf_snap.get("g4c_throttle_pct", v3c_ms.get("throttle_pct")),
        "regime": csv_reg or tf_snap.get("g4c_regime") or v3c_ms.get("regime") or "NORMAL",
        "rot_6m": csv_rot if csv_rot is not None else tf_snap.get("g4c_rot_6m", v3c_ms.get("rot_6m", 0)),
        "pulse_source": pulse_source,
    }
    res = (work, meta)
    _CACHE[ckey] = (sig, res)
    return res


def _nse_price_files(root: str = ".") -> List[str]:
    base = os.path.join(root, "data", "nse", "prices")
    if not os.path.isdir(base):
        return []
    return sorted(glob.glob(os.path.join(base, "*.parquet"))) + sorted(glob.glob(os.path.join(base, "d", "*.parquet")))


def _load_nse_rows_for(symbols: List[str], root: str = ".") -> pd.DataFrame:
    """Fast predicate-pushdown read of NSE OHLCV rows for a small list of symbols under `root`."""
    syms = sorted({_norm_sym(s) for s in symbols if _norm_sym(s)})
    if not syms:
        return pd.DataFrame()
    files = _nse_price_files(root)
    if not files:
        return pd.DataFrame()
    parts = []
    for f in files:
        try:
            p = pd.read_parquet(
                f,
                columns=["date", "symbol", "series", "close", "prev_close", "volume"],
                filters=[("symbol", "in", syms)],
            )
            if not p.empty:
                parts.append(p)
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    d["symbol"] = d["symbol"].astype(str).str.strip().str.upper()
    d["series"] = d["series"].astype(str).str.strip().str.upper()
    return d.dropna(subset=["date", "close"])


def _check_ret12m_10d_finite(candidate_syms: List[str], root: str = ".", as_of: str = "") -> Optional[set]:
    """Return subset of `candidate_syms` with a valid Ret_12M_10d on EQ/BE/BZ bars (matching tf_max_alpha.py)."""
    syms = sorted({_norm_sym(s) for s in candidate_syms if _norm_sym(s)})
    if not syms:
        return set()
    files = _nse_price_files(root)
    if not files:
        return None
    sig = (as_of, len(files), _mtime(files[-1]) if files else -1.0, tuple(syms))
    ckey = f"ret12m_ok:{os.path.abspath(root)}"
    hit = _CACHE.get(ckey)
    if hit and hit[0] == sig:
        return hit[1]

    d = _load_nse_rows_for(syms, root=root)
    if d.empty:
        return None
    d = d[d["series"].isin(["EQ", "BE", "BZ"])].copy()
    if as_of:
        try:
            d = d[d["date"] <= pd.Timestamp(as_of)]
        except Exception:
            pass
    if d.empty:
        _CACHE[ckey] = (sig, set())
        return set()

    # Load Nifty 50 calendar dates to measure exact 252-session lookback window
    idx_base = os.path.join(root, "data", "nse", "indices")
    idx_files = sorted(glob.glob(os.path.join(idx_base, "*.parquet"))) + sorted(glob.glob(os.path.join(idx_base, "d", "*.parquet")))
    cal_dates = None
    if idx_files:
        try:
            ix_parts = []
            for f in idx_files[-28:]:
                ix = pd.read_parquet(f, columns=["date", "index"])
                ix = ix[ix["index"].astype(str).str.strip().str.lower() == "nifty 50"]
                if not ix.empty:
                    ix_parts.append(ix["date"])
            if ix_parts:
                cal_s = pd.to_datetime(pd.concat(ix_parts, ignore_index=True)).dt.normalize().dropna().unique()
                cal_idx = pd.DatetimeIndex(sorted(cal_s))
                if as_of:
                    cal_idx = cal_idx[cal_idx <= pd.Timestamp(as_of)]
                if len(cal_idx) > 252:
                    cal_dates = (cal_idx[-253], cal_idx[-11])
        except Exception:
            cal_dates = None

    d["_sr"] = d["series"].map({"EQ": 0, "BE": 1, "BZ": 2}).fillna(9)
    d = d.sort_values(["symbol", "date", "_sr"]).drop_duplicates(["symbol", "date"], keep="first")

    ok_syms: set = set()
    for sym, grp in d.groupby("symbol"):
        if cal_dates is not None:
            d_252, d_10 = cal_dates
            g_dates = set(grp["date"])
            if d_252 in g_dates and d_10 in g_dates:
                c252 = float(grp.loc[grp["date"] == d_252, "close"].iloc[-1])
                c10 = float(grp.loc[grp["date"] == d_10, "close"].iloc[-1])
                if np.isfinite(c252) and c252 > 0 and np.isfinite(c10) and c10 > 0:
                    ok_syms.add(sym)
        else:
            if len(grp) >= 253:
                c252 = float(grp["close"].iloc[-253])
                c10 = float(grp["close"].iloc[-11])
                if np.isfinite(c252) and c252 > 0 and np.isfinite(c10) and c10 > 0:
                    ok_syms.add(sym)

    _CACHE[ckey] = (sig, ok_syms)
    return ok_syms


def _ohlcv_derived_metrics(symbols: List[str], *, root: str = ".", as_of: str = "") -> Dict[str, Dict[str, Any]]:
    """Compute dma100, dist_100dma_pct, vol_x_50m (shifted 50d median), and consecutive closes_below_ma50."""
    # Preserve original .NS / .BO suffix before stripping to bare symbol
    tk_by_sym: Dict[str, str] = {}
    for raw_s in symbols:
        ns = _norm_sym(raw_s)
        if not ns:
            continue
        raw_u = str(raw_s or "").strip().upper()
        tk = raw_u if raw_u.endswith((".NS", ".BO")) else f"{ns}.NS"
        if ns not in tk_by_sym or raw_u.endswith(".BO"):
            tk_by_sym[ns] = tk
    syms = sorted(tk_by_sym.keys())
    if not syms:
        return {}
    files = _nse_price_files(root)
    cp_path = os.path.join(root, "data", "cache", "close_panel.parquet")
    sig = (as_of, len(files), _mtime(files[-1]) if files else -1.0, _mtime(cp_path), tuple(syms))
    ckey = f"ohlcv_derived:{os.path.abspath(root)}:{','.join(syms)}"
    hit = _CACHE.get(ckey)
    if hit and hit[0] == sig:
        return hit[1]
    # Bound ohlcv_derived cache entries on miss only (never evict a valid hit)
    _od_keys = [k for k in list(_CACHE.keys()) if k.startswith("ohlcv_derived:") and k != ckey]
    if len(_od_keys) >= 24:
        for _old_k in _od_keys[:8]:
            _CACHE.pop(_old_k, None)

    out: Dict[str, Dict[str, Any]] = {}

    # Primary: fully corporate-action + demerger + rights + rename adjusted OHLCV via utils/nse_prices.py
    used_nse_prices = False
    if files and os.path.abspath(root) == os.path.abspath("."):
        try:
            from utils import nse_prices as _npx
            end_ts = (pd.Timestamp(as_of) + pd.Timedelta(days=1)) if as_of else (pd.Timestamp.today().normalize() + pd.Timedelta(days=1))
            start_ts = end_ts - pd.DateOffset(months=12)
            tks_ns = [tk_by_sym[s] for s in syms]
            hmap = _npx.history(tks_ns, start=start_ts, end=end_ts)
            for s, tk_ns in zip(syms, tks_ns):
                hdf = hmap.get(tk_ns)
                if hdf is None or hdf.empty:
                    continue
                if as_of:
                    hdf = hdf.loc[hdf.index <= pd.Timestamp(as_of)]
                if hdf.empty:
                    continue
                c_s = pd.to_numeric(hdf["Close"], errors="coerce").reset_index(drop=True)
                v_s = pd.to_numeric(hdf["Volume"], errors="coerce").reset_index(drop=True)
                valid_c = c_s.dropna()
                if valid_c.empty:
                    continue
                last_c = float(c_s.iloc[-1])
                ma100_s = c_s.rolling(100, min_periods=80).mean()
                dma100 = float(ma100_s.iloc[-1]) if pd.notna(ma100_s.iloc[-1]) else None
                dist100 = ((last_c / dma100 - 1.0) * 100.0) if (dma100 and dma100 > 0 and np.isfinite(last_c)) else None
                vmed = v_s.rolling(50, min_periods=30).median().shift(1)
                vm_last = float(vmed.iloc[-1]) if pd.notna(vmed.iloc[-1]) else np.nan
                v_last = float(v_s.iloc[-1]) if pd.notna(v_s.iloc[-1]) else np.nan
                vol_x_50m = (v_last / vm_last) if (np.isfinite(v_last) and np.isfinite(vm_last) and vm_last > 0) else None
                ma50_s = c_s.rolling(50, min_periods=50).mean()
                consec = 0
                for ci, mi in zip(reversed(c_s.values), reversed(ma50_s.values)):
                    if np.isfinite(ci) and np.isfinite(mi) and ci < mi:
                        consec += 1
                    else:
                        break
                out[s] = {
                    "dma100": dma100,
                    "dist_100dma_pct": dist100,
                    "vol_x_50m": vol_x_50m,
                    "closes_below_ma50": int(consec),
                }
            used_nse_prices = bool(out)
        except Exception:
            used_nse_prices = False

    # Fallback: direct parquet scan (e.g. isolated temp-root unit tests or missing nse_prices symbols)
    rem_syms = [s for s in syms if s not in out]
    if files and rem_syms:
        d = _load_nse_rows_for(rem_syms, root=root)
        if not d.empty:
            if as_of:
                try:
                    d = d[d["date"] <= pd.Timestamp(as_of)]
                except Exception:
                    pass
            pref = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
            d["_sr"] = d["series"].map(pref).fillna(9)
            d = d.sort_values(["symbol", "date", "_sr"]).drop_duplicates(["symbol", "date"], keep="first")
            for sym, grp in d.groupby("symbol"):
                g = grp.sort_values("date").reset_index(drop=True)
                c_raw = pd.to_numeric(g["close"], errors="coerce").values.astype(float)
                pc_raw = pd.to_numeric(g["prev_close"], errors="coerce").values.astype(float)
                v_raw = pd.to_numeric(g["volume"], errors="coerce").values.astype(float)
                # Exchange PREV_CLOSE split/bonus adjustment (matching utils/nse_prices.py)
                n = len(c_raw)
                if n >= 2:
                    fac = np.ones(n, dtype=float)
                    for i in range(1, n):
                        if np.isfinite(pc_raw[i]) and pc_raw[i] > 0 and np.isfinite(c_raw[i - 1]) and c_raw[i - 1] > 0:
                            r = pc_raw[i] / c_raw[i - 1]
                            if abs(r - 1.0) > 0.004 and 0.01 < r < 100.0:
                                fac[i] = r
                    cum = np.cumprod(fac[::-1])[::-1]
                    sc = np.r_[cum[1:], 1.0]
                    c_adj = c_raw * sc
                    v_adj = np.where(sc > 0, v_raw / sc, v_raw)
                else:
                    c_adj, v_adj = c_raw, v_raw

                c_s = pd.Series(c_adj)
                v_s = pd.Series(v_adj)
                valid_c = c_s.dropna()
                if valid_c.empty:
                    continue
                last_c = float(c_s.iloc[-1])
                ma100_s = c_s.rolling(100, min_periods=80).mean()
                dma100 = float(ma100_s.iloc[-1]) if pd.notna(ma100_s.iloc[-1]) else None
                dist100 = ((last_c / dma100 - 1.0) * 100.0) if (dma100 and dma100 > 0 and np.isfinite(last_c)) else None

                # Shifted 50-day median volume ratio (exact utils/forensics.py:342 formula)
                vmed = v_s.rolling(50, min_periods=30).median().shift(1)
                vm_last = float(vmed.iloc[-1]) if pd.notna(vmed.iloc[-1]) else np.nan
                v_last = float(v_s.iloc[-1]) if pd.notna(v_s.iloc[-1]) else np.nan
                vol_x_50m = (v_last / vm_last) if (np.isfinite(v_last) and np.isfinite(vm_last) and vm_last > 0) else None

                # Consecutive trailing closes below 50-DMA
                ma50_s = c_s.rolling(50, min_periods=50).mean()
                consec = 0
                for i in range(len(c_s) - 1, -1, -1):
                    ci, mi = c_s.iloc[i], ma50_s.iloc[i]
                    if pd.isna(ci) or pd.isna(mi):
                        break
                    if ci < mi:
                        consec += 1
                    else:
                        break
                closes_below = consec if pd.notna(ma50_s.iloc[-1]) else None

                out[sym] = {
                    "dma100": dma100,
                    "dist_100dma_pct": dist100,
                    "vol_x_50m": vol_x_50m,
                    "closes_below_ma50": closes_below,
                }

    # Fallback: close_panel.parquet for any missing symbols (e.g. unit tests without NSE parquets)
    missing = [s for s in syms if s not in out]
    if missing and os.path.exists(cp_path):
        try:
            cp = pd.read_parquet(cp_path)
            if not cp.empty:
                cp.index = pd.to_datetime(cp.index)
                cp = cp.sort_index()
                if as_of:
                    cp = cp.loc[cp.index <= pd.Timestamp(as_of)]
                for sym in missing:
                    col = sym + ".NS" if (sym + ".NS") in cp.columns else (sym if sym in cp.columns else None)
                    if not col:
                        continue
                    c_s = pd.to_numeric(cp[col], errors="coerce").dropna()
                    if c_s.empty:
                        continue
                    last_c = float(c_s.iloc[-1])
                    ma100 = float(c_s.rolling(100, min_periods=80).mean().iloc[-1]) if len(c_s) >= 80 else None
                    dist100 = ((last_c / ma100 - 1.0) * 100.0) if (ma100 and ma100 > 0) else None
                    ma50_s = c_s.rolling(50, min_periods=50).mean()
                    consec = 0
                    for i in range(len(c_s) - 1, -1, -1):
                        ci, mi = c_s.iloc[i], ma50_s.iloc[i]
                        if pd.isna(ci) or pd.isna(mi):
                            break
                        if ci < mi:
                            consec += 1
                        else:
                            break
                    out[sym] = {
                        "dma100": ma100,
                        "dist_100dma_pct": dist100,
                        "vol_x_50m": None,
                        "closes_below_ma50": consec if pd.notna(ma50_s.iloc[-1]) else None,
                    }
        except Exception:
            pass

    _CACHE[ckey] = (sig, out)
    return out


def _enriched_universe(root: str = ".") -> Tuple[pd.DataFrame, str]:
    """Return master DataFrame merged with PIT annual fundamentals, V3-Cycle pulse, valuation, and live book ranks."""
    master, as_of = _load_master_cached(root)
    if master.empty:
        return pd.DataFrame(), ""

    # Check composite cache signature
    tf_p = os.path.join(root, "data", "tf_max_alpha_snapshot.json")
    v3l_p = os.path.join(root, "data", "v3_lean_snapshot.json")
    v3c_p = os.path.join(root, "data", "v3_cycle_snapshot.json")
    cp_p = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    val_p = os.path.join(root, "data", "valuation_snapshot.csv")
    fa_p = os.path.join(root, "data", "fundamentals_annual.csv")
    surv_p = os.path.join(root, "data", "nse", "surveillance.csv")
    eq_p = os.path.join(root, "EQUITY_L.csv")
    sig = (as_of, _mtime(tf_p), _mtime(v3l_p), _mtime(v3c_p), _mtime(cp_p), _mtime(val_p), _mtime(fa_p), _mtime(surv_p), _mtime(eq_p))
    ckey = f"enriched:{os.path.abspath(root)}"
    hit = _CACHE.get(ckey)
    if hit and hit[0] == sig:
        return hit[1]

    df = master.copy()

    # 1. Merge canonical V3-Cycle sub-industry pulse (B1: single canonical authority)
    cp_df, _ = _load_canonical_cycle_pulse(root=root)
    if not cp_df.empty and "industry" in cp_df.columns:
        cp_map = cp_df.drop_duplicates("industry").set_index("industry")
        df["_v3_state"] = df["_industry"].map(cp_map["v3_state"]).fillna("UNMAPPED") if "v3_state" in cp_map.columns else "UNMAPPED"
        df["_v3_rank"] = df["_industry"].map(cp_map["v3_rank"]) if "v3_rank" in cp_map.columns else np.nan
        df["_v3_tier"] = df["_industry"].map(cp_map["v3_tier"]).fillna("") if "v3_tier" in cp_map.columns else ""
    else:
        df["_v3_state"] = "UNMAPPED"
        df["_v3_rank"] = np.nan
        df["_v3_tier"] = ""

    # 2. Merge strictly PIT annual fundamentals (+92d SEBI lag)
    fdf = _load_pit_funda_cached(root=root, as_of=as_of)
    for c in ("sales_yoy", "pat_yoy", "d_opm", "roce_eff", "d_roce", "bad_cash_3y", "inv_trap"):
        if not fdf.empty and c in fdf.columns:
            df[f"_pit_{c}"] = df["_sym"].map(fdf[c])
        else:
            df[f"_pit_{c}"] = np.nan

    # Keep unlagged Yahoo/master quarterly fields strictly separate from PIT annual (B7)
    rev_g = pd.to_numeric(df.get("revenueGrowth"), errors="coerce") * 100.0
    earn_g = pd.to_numeric(df.get("earningsQuarterlyGrowth", df.get("earningsGrowth")), errors="coerce") * 100.0
    df["_master_rev_g"] = rev_g
    df["_master_q_earn_g"] = earn_g
    df["_sales_yoy"] = df["_pit_sales_yoy"].fillna(rev_g)
    df["_pat_yoy"] = df["_pit_pat_yoy"].fillna(earn_g)
    df["_roce"] = df["_pit_roce_eff"].fillna(pd.to_numeric(df.get("roe"), errors="coerce") * 100.0)
    df["_d_opm"] = df["_pit_d_opm"]

    is_fin = df["_industry"].isin(FINANCIAL_INDS)
    bad_cash = df["_pit_bad_cash_3y"].fillna(0.0) == 1.0
    inv_trap = df["_pit_inv_trap"].fillna(0.0) == 1.0

    # Strictly mirror TF-MaxAlpha PIT Earnings Inflection Gate (S10/P16/R12 + PAT>=Sales + Forensics)
    ei_pit = (
        df["_pit_sales_yoy"].notna() & (df["_pit_sales_yoy"] >= 10.0)
        & df["_pit_pat_yoy"].notna() & (df["_pit_pat_yoy"] >= 16.0)
        & (df["_pit_pat_yoy"] >= df["_pit_sales_yoy"])
        & (is_fin | (df["_pit_roce_eff"].notna() & (df["_pit_roce_eff"] >= 12.0)))
        & (is_fin | (df["_pit_d_opm"].notna() & (df["_pit_d_opm"] >= -0.5)))
        & (~bad_cash) & (~inv_trap)
    )
    # Unlagged Yahoo/master quarterly acceleration (explicitly separated as Grade B, non-PIT)
    q_accel = (earn_g >= 20.0) & (rev_g >= 10.0)
    ei_unlagged_b = (~ei_pit) & q_accel & (df["_stage"] == 2) & (is_fin | (df["_roce"] >= 12.0)) & (~bad_cash) & (~inv_trap)
    df["_ei_pit_pass"] = ei_pit
    df["_ei_unlagged_q_pass"] = ei_unlagged_b
    df["_ei_pass"] = ei_pit
    df["_ei_grade"] = np.where(
        ei_pit & (df["_pit_pat_yoy"] >= 35.0) & (df["_pit_sales_yoy"] >= 18.0), "A+",
        np.where(ei_pit, "A", np.where(ei_unlagged_b, "B", ""))
    )
    df["_ei_source"] = np.where(
        ei_pit, "PIT_ANNUAL_92D",
        np.where(ei_unlagged_b, "UNLAGGED_YAHOO_QUARTERLY", "")
    )

    # 3. Merge live Model Book ranks (TF-MaxAlpha, G4c Shielded, V3-Lean)
    tf_snap = _load_json_cached(tf_p) or {}
    tf_rank_map = {_norm_sym(r["symbol"]): r.get("rank") for r in (tf_snap.get("top_ranked") or []) if r.get("symbol")}
    g4c_rank_map = {_norm_sym(r["symbol"]): r.get("g4c_rank") for r in (tf_snap.get("g4c_top_ranked") or []) if r.get("symbol")}
    tf_hold_set = {_norm_sym(h["symbol"]) for h in (tf_snap.get("holdings") or []) if h.get("symbol")}
    g4c_hold_set = {_norm_sym(h["symbol"]) for h in (tf_snap.get("g4c_holdings") or []) if h.get("symbol")}

    v3l_snap = _load_json_cached(v3l_p) or {}
    v3l_rank_map = {}
    v3l_rows = (
        v3l_snap.get("leaderboard_top25")
        or v3l_snap.get("top_ranked")
        or v3l_snap.get("top_picks")
        or []
    )
    for idx, r in enumerate(v3l_rows, start=1):
        s = _norm_sym(r.get("symbol") or r.get("ticker", ""))
        if s:
            rk = r.get("elig_rank") or r.get("rank") or r.get("full_rank") or idx
            v3l_rank_map[s] = int(rk)
    v3l_hold_set = {_norm_sym(h.get("symbol") or h.get("ticker", "")) for h in (v3l_snap.get("holdings") or [])}

    df["_tf_rank"] = df["_sym"].map(tf_rank_map)
    df["_g4c_rank"] = df["_sym"].map(g4c_rank_map)
    df["_v3_lean_rank"] = df["_sym"].map(v3l_rank_map)
    df["_in_tf_book"] = df["_sym"].isin(tf_hold_set)
    df["_in_g4c_book"] = df["_sym"].isin(g4c_hold_set)
    df["_in_v3l_book"] = df["_sym"].isin(v3l_hold_set)

    # 3b. Surveillance & EQ-series eligibility (B4: mirror tf_max_alpha.py)
    from utils import v3_lean as v3
    surv_map = v3._load_surveillance_map(root=root)
    eq_set = v3._load_equity_set(root=root)
    df["_surveillance"] = df["_sym"].map(surv_map).fillna("")
    df["_hard_blocked"] = df["_surveillance"].map(_is_hard_surv_tf)
    is_eq_series = df["_sym"].isin(eq_set) if eq_set else pd.Series(True, index=df.index)

    # Strict DMA stack (Close > 200DMA & 50DMA > 200DMA, both finite > 0) matching tf_max_alpha.py:360-361
    med_turn = pd.to_numeric(df.get("med_turn_20d_cr"), errors="coerce")
    df["_med_turn_cr"] = med_turn
    dma_stack_ok = (
        df["_d200"].notna() & (df["_d200"] > 0)
        & df["_d50"].notna() & (df["_d50"] > 0)
        & df["_px"].notna() & (df["_px"] > df["_d200"])
        & (df["_d50"] > df["_d200"])
    )
    tf_pre = (
        is_eq_series
        & (~df["_hard_blocked"])
        & (df["_px"] >= 20.0) & (med_turn >= 5.0)
        & dma_stack_ok
        & df["_dist_52wh"].notna() & (df["_dist_52wh"] >= -18.0)
        & ei_pit
    )

    # Ret_12M_10d finiteness check (exact on NSE EQ/BE/BZ bars for candidates; fallback to simba_bars/return_1y)
    cand_syms = df.loc[tf_pre, "_sym"].tolist()
    ret12_ok_set = _check_ret12m_10d_finite(cand_syms, root=root, as_of=as_of) if cand_syms else set()
    if ret12_ok_set is not None:
        ret12_ok = df["_sym"].isin(ret12_ok_set) | df["_tf_rank"].notna()
    else:
        bars_col = pd.to_numeric(df.get("simba_bars"), errors="coerce") if "simba_bars" in df.columns else pd.Series(np.nan, index=df.index)
        ret1y_col = pd.to_numeric(df.get("return_1y"), errors="coerce") if "return_1y" in df.columns else pd.Series(np.nan, index=df.index)
        ret12_ok = (bars_col.isna() | (bars_col >= 253)) & (ret1y_col.notna() if "return_1y" in df.columns else True)

    df["_tf_elig_now"] = tf_pre & ret12_ok
    df["_g4c_elig_now"] = df["_tf_elig_now"] & df["_v3_state"].isin(["CLEAN_STAGE2", "START_v3"])

    # 4. Merge valuation rating (valuation_snapshot.csv stores bare symbols -> match via _sym!)
    val_df = _load_csv_cached(val_p)
    if not val_df.empty and "ticker" in val_df.columns:
        vtmp = val_df.copy()
        vtmp["_vsym"] = vtmp["ticker"].map(_norm_sym)
        vmap = vtmp.drop_duplicates("_vsym").set_index("_vsym")
        df["_val_rating"] = df["_sym"].map(vmap["rating"]).fillna("") if "rating" in vmap.columns else ""
        df["_val_p50"] = pd.to_numeric(df["_sym"].map(vmap["p50"]), errors="coerce") if "p50" in vmap.columns else np.nan
    else:
        df["_val_rating"] = ""
        df["_val_p50"] = np.nan

    # 5. Setup tags for natural-language screening
    hi52_bo = pd.to_numeric(df.get("hi52_bo_days"), errors="coerce")
    ath_bo = pd.to_numeric(df.get("ath_bo_days"), errors="coerce")
    sq_bo = pd.to_numeric(df.get("sq_days"), errors="coerce")
    hi52_ok = df["hi52_bo_held"].ne(False) if "hi52_bo_held" in df.columns else pd.Series(True, index=df.index)
    ath_ok = df["ath_bo_held"].ne(False) if "ath_bo_held" in df.columns else pd.Series(True, index=df.index)
    sq_ok = df["sq_held"].ne(False) if "sq_held" in df.columns else pd.Series(True, index=df.index)
    vcp = df["simba_vcp"].eq(True) if "simba_vcp" in df.columns else pd.Series(False, index=df.index)
    dryup = df["simba_dryup"].eq(True) if "simba_dryup" in df.columns else pd.Series(False, index=df.index)
    base_rng = pd.to_numeric(df.get("simba_base_range"), errors="coerce") if "simba_base_range" in df.columns else pd.Series(np.nan, index=df.index)
    m_piv_any = pd.to_numeric(df.get("simba_m_pivot"), errors="coerce").gt(0) if "simba_m_pivot" in df.columns else pd.Series(False, index=df.index)
    m_since = pd.to_numeric(df.get("simba_m_since"), errors="coerce") if "simba_m_since" in df.columns else pd.Series(np.nan, index=df.index)
    # simba_m_pivot stays populated for 60 sessions; only treat <=5 sessions old as FRESH_BREAKOUT!
    m_piv_fresh = m_piv_any & (m_since.notna() & (m_since <= 5))
    chg_p = pd.to_numeric(df.get("change_p"), errors="coerce").fillna(0.0)
    ret_1w = pd.to_numeric(df.get("return_1w"), errors="coerce").fillna(0.0)

    df["_is_50dma_bounce"] = (
        (df["_stage"] == 2)
        & (df["_dist_50dma"] >= -3.0) & (df["_dist_50dma"] <= 4.5)
        & ((chg_p >= -1.0) | (ret_1w >= 0.0) | dryup | vcp)
    )
    df["_is_near_breakout"] = (
        (df["_stage"] == 2)
        & (
            ((df["_dist_52wh"] >= -8.0) & (df["_dist_52wh"] <= 0.5))
            | vcp | dryup | m_piv_fresh
            | (base_rng.notna() & (base_rng <= 15.0) & (df["_dist_52wh"] >= -12.0))
        )
    )
    df["_is_fresh_breakout"] = (
        (hi52_bo.notna() & (hi52_bo <= 5) & hi52_ok)
        | (ath_bo.notna() & (ath_bo <= 5) & ath_ok)
        | (sq_bo.notna() & (sq_bo <= 5) & sq_ok)
        | m_piv_fresh
    )
    df["_is_vcp_dryup"] = vcp | dryup

    res = (df, as_of)
    _CACHE[ckey] = (sig, res)
    return res


def _row_summary(r: pd.Series, ohlcv_extra: Optional[Dict[str, Any]] = None) -> dict:
    tags = []
    if bool(r.get("_is_fresh_breakout")):
        tags.append("FRESH_BREAKOUT")
    if bool(r.get("_is_near_breakout")):
        tags.append("NEAR_BREAKOUT")
    if bool(r.get("_is_50dma_bounce")):
        tags.append("50DMA_BOUNCE")
    if bool(r.get("_is_vcp_dryup")):
        tags.append("VCP/DRYUP")
    if bool(r.get("_in_g4c_book")):
        tags.append("HELD_G4C")
    if bool(r.get("_in_tf_book")):
        tags.append("HELD_TF")
    if bool(r.get("_in_v3l_book")):
        tags.append("HELD_V3LEAN")
    if bool(r.get("_hard_blocked")):
        tags.append("HARD_SURVEILLANCE")
    # Compact SIMBA v1 + v2 flags (zero extra I/O)
    sb_flags: Dict[str, Any] = {}
    if pd.notna(r.get("simba_stage")):
        try:
            from utils import simba as _SB
            sb_flags = _SB.simba_flags_row(r)
        except Exception:
            sb_flags = {}
    out = {
        "symbol": r["_sym"],
        "name": r.get("name", ""),
        "industry": r["_industry"],
        "v3_sector_state": r["_v3_state"],
        "v3_sector_rank": r["_v3_rank"],
        "close": r["_px"],
        "change_pct": r.get("change_p"),
        "stage": int(r["_stage"]),
        "dist_50dma_pct": r["_dist_50dma"],
        "dist_200dma_pct": r["_dist_200dma"],
        "dist_52wh_pct": r["_dist_52wh"],
        "rs_3m": r.get("rs_3m"),
        "med_turn_cr": r["_med_turn_cr"],
        "ei_grade": r["_ei_grade"],
        "ei_pit_pass": bool(r.get("_ei_pit_pass", False)),
        "ei_source": r.get("_ei_source", ""),
        "sales_yoy_pct": r["_sales_yoy"],
        "pat_yoy_pct": r["_pat_yoy"],
        "d_opm_pp": r["_d_opm"],
        "roce_pct": r["_roce"],
        "tf_eligible": bool(r["_tf_elig_now"]),
        "g4c_eligible": bool(r["_g4c_elig_now"]),
        "g4c_rank": r["_g4c_rank"],
        "tf_rank": r["_tf_rank"],
        "v3_lean_rank": r["_v3_lean_rank"],
        "surveillance": r.get("_surveillance", ""),
        "hard_blocked": bool(r.get("_hard_blocked", False)),
        "fx_state": r.get("fx_state", ""),
        "fx_action": r.get("fx_action", ""),
        "fx_entry": r.get("fx_entry"),
        "fx_stop": r.get("fx_stop"),
        "fx_signature": r.get("fx_signature"),
        "fx_shakeout": r.get("fx_shakeout"),
        "val_rating": r["_val_rating"],
        "setup_tags": tags,
        "simba_g_core": sb_flags.get("simba_g_core"),
        "simba_mtf": sb_flags.get("simba_mtf"),
        "simba_caution_v2": sb_flags.get("simba_caution_v2"),
        "simba_tags": sb_flags.get("simba_tags") or [],
    }
    if ohlcv_extra is not None:
        out["dma100"] = ohlcv_extra.get("dma100")
        out["dist_100dma_pct"] = ohlcv_extra.get("dist_100dma_pct")
        out["vol_x_50m"] = ohlcv_extra.get("vol_x_50m")
        out["closes_below_ma50"] = ohlcv_extra.get("closes_below_ma50")
    return out


# ===================================================================== TOOL 1
def screen_stocks(
    *,
    stage: Optional[int] = None,
    earnings_inflection: bool = False,
    include_unlagged_grade_b: bool = False,
    min_ei_grade: Optional[str] = None,
    book_eligible: Optional[str] = None,
    setup: Optional[str] = None,
    dist_50dma_min: Optional[float] = None,
    dist_50dma_max: Optional[float] = None,
    dist_200dma_min: Optional[float] = None,
    dist_200dma_max: Optional[float] = None,
    max_dist_52wh_pct: Optional[float] = None,
    sector_state: Optional[str] = None,
    industry: Optional[str] = None,
    min_turn_cr: float = 5.0,
    min_rs_3m: Optional[float] = None,
    min_sales_yoy: Optional[float] = None,
    min_pat_yoy: Optional[float] = None,
    min_roce: Optional[float] = None,
    min_stock_score: Optional[int] = None,
    hide_veto: bool = False,
    sort_by: str = "composite",
    limit: int = 15,
    root: str = ".",
) -> dict:
    """Deterministic multi-factor screener across all dashboard engines (Stage, EI, 50-DMA bounce, breakout, V3-Cycle)."""
    df, as_of = _enriched_universe(root=root)
    if df.empty:
        return {"error": "Market master cache not available."}

    m = pd.Series(True, index=df.index)
    filters: Dict[str, Any] = {}

    if min_turn_cr is not None and float(min_turn_cr) > 0:
        m &= df["_med_turn_cr"].fillna(0.0) >= float(min_turn_cr)
        filters["min_turn_cr"] = float(min_turn_cr)

    if stage is not None:
        m &= df["_stage"] == int(stage)
        filters["stage"] = int(stage)

    if earnings_inflection:
        allow_b = bool(include_unlagged_grade_b) or (str(min_ei_grade or "").strip().upper() == "B")
        if allow_b:
            m &= df["_ei_pit_pass"] | df["_ei_unlagged_q_pass"]
            filters["include_unlagged_grade_b"] = True
        else:
            m &= df["_ei_pit_pass"]
            filters["ei_mode"] = "STRICT_PIT_92D"
        filters["earnings_inflection"] = True

    if min_ei_grade:
        g = str(min_ei_grade).strip().upper()
        allowed = {"A+": {"A+"}, "A": {"A+", "A"}, "B": {"A+", "A", "B"}}.get(g, {"A+", "A"})
        m &= df["_ei_grade"].isin(allowed)
        filters["min_ei_grade"] = g

    if book_eligible:
        bk = str(book_eligible).strip().upper()
        if bk == "G4C":
            m &= df["_g4c_elig_now"]
        elif bk in ("TF", "TF_MAX_ALPHA"):
            m &= df["_tf_elig_now"]
        elif bk in ("V3_LEAN", "V3L"):
            m &= df["_v3_lean_rank"].notna()
        elif bk == "ANY":
            m &= df["_g4c_elig_now"] | df["_tf_elig_now"] | df["_v3_lean_rank"].notna()
        filters["book_eligible"] = bk

    if setup:
        su = str(setup).strip().lower().replace("-", "_").replace(" ", "_")
        if su in ("50dma_bounce", "50_dma_bounce", "bounce_50dma", "pullback_50dma"):
            m &= df["_is_50dma_bounce"]
        elif su in ("near_breakout", "about_to_breakout", "breakout_watch", "coil"):
            m &= df["_is_near_breakout"]
        elif su in ("fresh_breakout", "breakout", "breakout_now"):
            m &= df["_is_fresh_breakout"]
        elif su in ("vcp", "vcp_dryup", "dryup", "tight_base"):
            m &= df["_is_vcp_dryup"]
        elif su in ("breakout_or_50dma_bounce", "actionable"):
            m &= df["_is_near_breakout"] | df["_is_50dma_bounce"] | df["_is_fresh_breakout"]
        filters["setup"] = su

    if dist_50dma_min is not None:
        m &= df["_dist_50dma"].notna() & (df["_dist_50dma"] >= float(dist_50dma_min))
        filters["dist_50dma_min"] = float(dist_50dma_min)
    if dist_50dma_max is not None:
        m &= df["_dist_50dma"].notna() & (df["_dist_50dma"] <= float(dist_50dma_max))
        filters["dist_50dma_max"] = float(dist_50dma_max)
    if dist_200dma_min is not None:
        m &= df["_dist_200dma"].notna() & (df["_dist_200dma"] >= float(dist_200dma_min))
        filters["dist_200dma_min"] = float(dist_200dma_min)
    if dist_200dma_max is not None:
        m &= df["_dist_200dma"].notna() & (df["_dist_200dma"] <= float(dist_200dma_max))
        filters["dist_200dma_max"] = float(dist_200dma_max)
    if max_dist_52wh_pct is not None:
        # Within X% of 52W high means dist_52wh >= -abs(X)
        bound = -abs(float(max_dist_52wh_pct))
        m &= df["_dist_52wh"].notna() & (df["_dist_52wh"] >= bound)
        filters["max_dist_52wh_pct"] = abs(float(max_dist_52wh_pct))

    if sector_state:
        ss = str(sector_state).strip().upper()
        if ss in ("CLEAN", "CLEAN_STAGE2", "CLEAN_OR_START"):
            m &= df["_v3_state"].isin(["CLEAN_STAGE2", "START_v3"])
        elif ss == "TOP5":
            m &= df["_v3_rank"].notna() & (df["_v3_rank"] <= 5)
        elif ss == "START_V3":
            m &= df["_v3_state"] == "START_v3"
        elif ss == "HARD_EXIT":
            m &= df["_v3_state"] == "HARD_EXIT"
        filters["sector_state"] = ss

    if industry:
        q_ind = str(industry).strip().lower()
        m &= df["_industry"].astype(str).str.lower().str.contains(q_ind, regex=False)
        filters["industry"] = industry

    if min_rs_3m is not None:
        m &= pd.to_numeric(df.get("rs_3m"), errors="coerce") >= float(min_rs_3m)
        filters["min_rs_3m"] = float(min_rs_3m)
    if min_sales_yoy is not None:
        m &= df["_sales_yoy"] >= float(min_sales_yoy)
        filters["min_sales_yoy"] = float(min_sales_yoy)
    if min_pat_yoy is not None:
        m &= df["_pat_yoy"] >= float(min_pat_yoy)
        filters["min_pat_yoy"] = float(min_pat_yoy)
    if min_roce is not None:
        m &= df["_roce"] >= float(min_roce)
        filters["min_roce"] = float(min_roce)

    sub = df[m].copy()
    matched = int(len(sub))
    if sub.empty:
        return _sanitize({
            "as_of": as_of,
            "matched_count": 0,
            "returned_count": 0,
            "filters_applied": filters,
            "results": [],
        })

    # Composite quality-momentum ranking for sorting
    rs3 = pd.to_numeric(sub.get("rs_3m"), errors="coerce").fillna(0.0)
    ov = pd.to_numeric(sub.get("overall"), errors="coerce").fillna(50.0)
    sub["_comp_sort"] = (
        sub["_g4c_elig_now"].astype(float) * 35.0
        + (sub["_ei_grade"] == "A+").astype(float) * 20.0
        + (sub["_ei_grade"] == "A").astype(float) * 12.0
        + (sub["_v3_state"].isin(["CLEAN_STAGE2", "START_v3"])).astype(float) * 15.0
        + (sub["_v3_rank"].fillna(99) <= 5).astype(float) * 10.0
        + rs3.clip(-30, 80) * 0.4
        + sub["_pat_yoy"].fillna(0).clip(-50, 150) * 0.15
        + ov * 0.15
    )

    sb = str(sort_by or "composite").strip().lower()
    score_map: Dict[str, Dict[str, Any]] = {}
    if sb == "stock_score" or min_stock_score is not None or hide_veto:
        try:
            from utils import stock_rating as _sr_mcp
            sdf = _sr_mcp.score_universe(sub, root=root)
            if not sdf.empty:
                score_map = {str(r["sym"]): r for r in sdf.to_dict("records")}
                sub["_stock_score"] = sub["_sym"].map(lambda s: score_map.get(s, {}).get("stock_score", np.nan))
                sub["_veto_capped"] = sub["_sym"].map(lambda s: bool(score_map.get(s, {}).get("veto_capped", False)))
                if min_stock_score is not None:
                    sub = sub[pd.to_numeric(sub["_stock_score"], errors="coerce") >= int(min_stock_score)]
                    filters["min_stock_score"] = int(min_stock_score)
                if hide_veto:
                    sub = sub[~sub["_veto_capped"]]
                    filters["hide_veto"] = True
                matched = int(len(sub))
        except Exception:
            pass

    if sb == "stock_score" and "_stock_score" in sub.columns:
        sub = sub.sort_values(["_stock_score", "_comp_sort"], ascending=[False, False], na_position="last")
    elif sb == "dist_50dma":
        sub["_abs_d50"] = sub["_dist_50dma"].abs()
        sub = sub.sort_values(["_abs_d50", "_comp_sort"], ascending=[True, False])
    elif sb == "dist_52wh":
        sub = sub.sort_values(["_dist_52wh", "_comp_sort"], ascending=[False, False])
    elif sb == "rs_3m":
        sub = sub.sort_values("rs_3m", ascending=False, na_position="last")
    elif sb == "pat_yoy":
        sub = sub.sort_values("_pat_yoy", ascending=False, na_position="last")
    elif sb == "overall":
        sub = sub.sort_values("overall", ascending=False, na_position="last")
    elif sb == "turn_cr":
        sub = sub.sort_values("_med_turn_cr", ascending=False, na_position="last")
    elif sb == "v3_lean_rank" or (sb == "composite" and str(book_eligible or "").strip().upper() in ("V3_LEAN", "V3L")):
        sub = sub.sort_values(["_v3_lean_rank", "_comp_sort"], ascending=[True, False], na_position="last")
    else:
        sub = sub.sort_values("_comp_sort", ascending=False)

    lim = max(1, min(int(limit or 15), 40))
    rows = []
    for i in range(min(len(sub), lim)):
        r_sum = _row_summary(sub.iloc[i])
        sm_i = score_map.get(str(sub.iloc[i]["_sym"]))
        if sm_i:
            from utils.stock_rating import PILLAR_WEIGHTS as _PW_MCP
            r_sum["stock_score"] = int(sm_i["stock_score"])
            r_sum["stock_grade"] = str(sm_i["grade"])
            r_sum["pillar_pts"] = {
                f"{pk}_{_PW_MCP[pk]}": float(sm_i[f"pts_{pk}"])
                for pk in ("cycle", "trend", "business", "setup", "valuation")
            }
            r_sum["veto_cap"] = sm_i["veto_cap"]
            r_sum["veto_reason"] = sm_i["veto_reason"] or None
        rows.append(r_sum)
    return _sanitize({
        "as_of": as_of,
        "matched_count": matched,
        "returned_count": len(rows),
        "filters_applied": filters,
        "results": rows,
    })


def _dossier_simba_flags(r: pd.Series, sym_exact: str, *, root: str = ".") -> dict:
    """Full SIMBA v1 + v2 flags + 15-stock shadow book membership for `get_stock_dossier`."""
    out: Dict[str, Any] = {}
    if pd.notna(r.get("simba_stage")):
        try:
            from utils import simba as _SB
            out = _SB.simba_flags_row(r)
        except Exception:
            out = {}
    sb_snap = _load_json_cached(os.path.join(root, "data", "simba_books_snapshot.json")) or {}
    v2_h = {_norm_sym(x.get("symbol")): x for x in ((sb_snap.get("v2_backtested") or {}).get("holdings") or [])}
    v1_h = {_norm_sym(x.get("symbol")): x for x in ((sb_snap.get("v1_classic") or {}).get("holdings") or [])}
    out["simba_v2_book_held"] = sym_exact in v2_h
    out["simba_v1_book_held"] = sym_exact in v1_h
    if sym_exact in v2_h:
        out["simba_v2_book_rank"] = v2_h[sym_exact].get("rank")
        out["simba_v2_book_tag"] = v2_h[sym_exact].get("reason_tag")
    if sym_exact in v1_h:
        out["simba_v1_book_rank"] = v1_h[sym_exact].get("rank")
        out["simba_v1_book_tag"] = v1_h[sym_exact].get("reason_tag")
    return out


# ===================================================================== TOOL 2
def get_stock_dossier(symbol: str, *, root: str = ".") -> dict:
    """Return full cross-engine telemetry for a single NSE stock."""
    sym = _norm_sym(symbol)
    if not sym:
        return {"error": "Please provide a valid NSE symbol (e.g. ACUTAAS, LAURUSLABS, MCX)."}

    df, as_of = _enriched_universe(root=root)
    if df.empty:
        return {"error": "Market master cache not available."}

    hit = df[df["_sym"] == sym]
    if hit.empty:
        # Try name substring match as helpful fallback
        hit = df[df["name"].astype(str).str.upper().str.contains(sym, regex=False)]
        if hit.empty:
            return {"error": f"Symbol '{sym}' not found in latest market master ({as_of})."}
    r = hit.iloc[0]
    tk = str(r["ticker"])
    sym_exact = str(r["_sym"])

    # Derived OHLCV metrics (B7: dma100, dist_100dma_pct, vol_x_50m, closes_below_ma50)
    ohlcv_map = _ohlcv_derived_metrics([sym_exact], root=root, as_of=as_of)
    ohlcv = ohlcv_map.get(sym_exact, {})

    # Canonical sub-industry pulse detail (B1: single canonical V3-Cycle authority)
    cp_df, cp_meta = _load_canonical_cycle_pulse(root=root)
    sec_detail = {}
    if not cp_df.empty and "industry" in cp_df.columns:
        sh = cp_df[cp_df["industry"] == r["_industry"]]
        if not sh.empty:
            s0 = sh.iloc[0]
            sec_detail = {
                "industry": r["_industry"],
                "v3_state": s0.get("v3_state"),
                "v3_rank": s0.get("v3_rank"),
                "v3_tier": s0.get("v3_tier_label", s0.get("v3_tier")),
                "v3_ew4_score": s0.get("v3_ew4_score"),
                "b50_pct": s0.get("b50"),
                "b200_pct": s0.get("b200"),
                "dist_dma200_pct": s0.get("dist_dma200"),
                "rs_63": s0.get("rs_63"),
                "signed_dacc": s0.get("signed_dacc"),
                "pulse_source": cp_meta.get("pulse_source"),
            }

    # Valuation detail (valuation_snapshot.csv stores bare symbols without .NS)
    val_df = _load_csv_cached(os.path.join(root, "data", "valuation_snapshot.csv"))
    val_detail = {}
    if not val_df.empty and "ticker" in val_df.columns:
        v_sym = val_df["ticker"].astype(str).str.upper().str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False)
        vh = val_df[v_sym == sym_exact]
        if not vh.empty:
            v0 = vh.iloc[0]
            val_detail = {
                "status": v0.get("status"),
                "rating": v0.get("rating"),
                "label": v0.get("label"),
                "track": v0.get("track"),
                "cmp_pct": v0.get("cmp_pct"),
                "p10": v0.get("p10"),
                "p50": v0.get("p50"),
                "p90": v0.get("p90"),
                "spot_mult": v0.get("spot_mult"),
                "base_mult": v0.get("base_mult"),
                "mult_kind": v0.get("mult_kind"),
                "expectations_gap_pp": v0.get("expectations_gap_pp"),
                "cf_upside_pct": v0.get("cf_upside_pct"),
                "trap_flags": v0.get("trap_flags"),
                "rerate_flags": v0.get("rerate_flags"),
                "earnings_quality_cliff": v0.get("earnings_quality_cliff"),
                "pivot_stage": v0.get("pivot_stage"),
                "clean_pivot": v0.get("clean_pivot"),
                "cyclical_low_pe_mirage": v0.get("cyclical_low_pe_mirage"),
                "high_conviction_trough": v0.get("high_conviction_trough"),
                "weak_smallcap_avoid": v0.get("weak_smallcap_avoid"),
                "top250_ranking_caveat": v0.get("top250_ranking_caveat"),
                "near_zero_eps_guard": v0.get("near_zero_eps_guard"),
                "confirmed_2q_pat_fall": v0.get("confirmed_2q_pat_fall"),
                "quality_grade": v0.get("q_grade"),
                "quality_note": v0.get("q_note"),
            }

    # Winner Archetype Pattern Fingerprint (VolComp, Dormant_Leader, Ignition_Thrust, QtrEI, Climax, Exit Watch)
    winner_fp = {}
    try:
        from utils import winner_radar as _wr
        winner_fp = _wr.lookup_symbol(sym_exact, root=root)
    except Exception:
        winner_fp = {}

    # Recent breakout & consensus hits
    bo_df = _load_csv_cached(os.path.join(root, "data", "breakout_log.csv"))
    bo_hits = []
    if not bo_df.empty and "ticker" in bo_df.columns:
        # breakout_log.csv is sorted descending by breakout_date -> head(3) is the 3 MOST RECENT breakouts
        bh = bo_df[bo_df["ticker"] == tk].sort_values("breakout_date", ascending=False).head(3)
        for _, b0 in bh.iterrows():
            bo_hits.append({
                "date": b0.get("breakout_date"),
                "kind": b0.get("kind"),
                "vol_x": b0.get("vol_x"),
                "held": b0.get("held"),
                "return_pct": b0.get("return_pct"),
            })

    out = {
        "as_of": as_of,
        "summary": _row_summary(r, ohlcv_extra=ohlcv),
        "price_and_trend": {
            "close": r["_px"],
            "previous_close": r.get("previousClose"),
            "change_pct": r.get("change_p"),
            "dma50": r["_d50"],
            "dma100": ohlcv.get("dma100"),
            "dma200": r["_d200"],
            "high_52w": r.get("fiftyTwoWeekHigh"),
            "low_52w": r.get("fiftyTwoWeekLow"),
            "dist_50dma_pct": r["_dist_50dma"],
            "dist_100dma_pct": ohlcv.get("dist_100dma_pct"),
            "dist_200dma_pct": r["_dist_200dma"],
            "dist_52wh_pct": r["_dist_52wh"],
            "closes_below_ma50": ohlcv.get("closes_below_ma50"),
            "return_1w": r.get("return_1w"),
            "return_1m": r.get("return_1m"),
            "return_3m": r.get("return_3m"),
            "return_6m": r.get("return_6m"),
            "return_1y": r.get("return_1y"),
            "rs_3m": r.get("rs_3m"),
            "comp_rs": r.get("comp_rs"),
            "med_turn_20d_cr": r["_med_turn_cr"],
            "vol_x_50m": ohlcv.get("vol_x_50m"),
            "simba_vol_x": r.get("simba_vol_x"),
            "vol_badge": r.get("vol_badge"),
            "ud_ratio": r.get("ud_ratio"),
        },
        "simba_and_technicals": {
            "stage": int(r["_stage"]),
            "simba_vcp": r.get("simba_vcp"),
            "simba_dryup": r.get("simba_dryup"),
            "simba_base_range": r.get("simba_base_range"),
            "simba_m_pivot": r.get("simba_m_pivot"),
            "simba_rsi_d": r.get("simba_rsi_d"),
            "simba_rsi_w": r.get("simba_rsi_w"),
            "simba_caution": r.get("simba_caution"),
            "simba_flags": _dossier_simba_flags(r, sym_exact, root=root),
            "fx_gate1": r.get("fx_gate1"),
            "fx_state": r.get("fx_state"),
            "fx_action": r.get("fx_action"),
            "fx_entry": r.get("fx_entry"),
            "fx_shelf_top": r.get("fx_shelf_top"),
            "fx_stop": r.get("fx_stop"),
            "fx_stop_pct": r.get("fx_stop_pct"),
            "fx_t1": r.get("fx_t1"),
            "fx_t2": r.get("fx_t2"),
            "fx_adx": r.get("fx_adx"),
            "fx_supply": r.get("fx_supply"),
            "fx_signature": r.get("fx_signature"),
            "fx_shakeout": r.get("fx_shakeout"),
        },
        "fundamentals_pit": {
            "ei_grade": r["_ei_grade"],
            "ei_pass": bool(r["_ei_pit_pass"]),
            "ei_pit_pass": bool(r["_ei_pit_pass"]),
            "ei_unlagged_q_pass": bool(r["_ei_unlagged_q_pass"]),
            "ei_source": r["_ei_source"],
            "pit_sales_yoy_pct": r["_pit_sales_yoy"],
            "pit_pat_yoy_pct": r["_pit_pat_yoy"],
            "pit_d_opm_pp": r["_pit_d_opm"],
            "pit_roce_pct": r["_pit_roce_eff"],
            "pit_d_roce_pp": r["_pit_d_roce"],
            "unlagged_master_rev_growth_pct": r["_master_rev_g"],
            "unlagged_master_q_earn_growth_pct": r["_master_q_earn_g"],
            "bad_cash_3y": bool(r["_pit_bad_cash_3y"] == 1.0),
            "inv_trap": bool(r["_pit_inv_trap"] == 1.0),
            "pe": r.get("pe"),
            "pb": r.get("pb"),
            "debt_to_equity": r.get("debtToEquity"),
            "market_cap_cr": (float(r["marketCap"]) / 1e7) if pd.notna(r.get("marketCap")) else None,
        },
        "sector_cycle": sec_detail,
        "valuation": val_detail,
        "winner_pattern_fingerprint": winner_fp,
        "model_books": {
            "tf_max_alpha_eligible": bool(r["_tf_elig_now"]),
            "g4c_shielded_eligible": bool(r["_g4c_elig_now"]),
            "tf_rank": r["_tf_rank"],
            "g4c_rank": r["_g4c_rank"],
            "v3_lean_rank": r["_v3_lean_rank"],
            "held_in_g4c": bool(r["_in_g4c_book"]),
            "held_in_tf": bool(r["_in_tf_book"]),
            "held_in_v3_lean": bool(r["_in_v3l_book"]),
            "surveillance": r.get("_surveillance", ""),
            "hard_blocked": bool(r.get("_hard_blocked", False)),
        },
        "recent_breakouts": bo_hits,
    }
    try:
        from utils import model_a_benchmark as _MA
        _mab = _MA.score_stock_model_a(sym_exact, root=root, write_cache=False)
        if _mab.get("status") == "OK":
            _top_drv = sorted(
                _mab.get("drivers") or [],
                key=lambda d: abs(float(d.get("impact_2y_pp") or 0.0)),
                reverse=True,
            )[:6]
            out["model_a_benchmark"] = {
                "status": "OK",
                "fy": _mab.get("fy"),
                "in_nifty500": bool(_mab.get("in_nifty500")),
                "is_cyc": bool(_mab.get("is_cyc")),
                "model_a_1y_pct": _mab.get("model_a_1y_pct"),
                "model_a_2y_pct": _mab.get("model_a_2y_pct"),
                "naive_1y_pct": _mab.get("naive_1y_pct"),
                "naive_2y_pct": _mab.get("naive_2y_pct"),
                "shrinkage_gap_1y_pp": _mab.get("shrinkage_gap_1y_pp"),
                "shrinkage_gap_2y_pp": _mab.get("shrinkage_gap_2y_pp"),
                "signal_label": _mab.get("signal_label"),
                "drivers": _top_drv,
                "oos_meta": _mab.get("oos_meta"),
            }
        else:
            out["model_a_benchmark"] = {"status": _mab.get("status"), "reason": _mab.get("reason", "")}
    except Exception:
        pass
    try:
        _, _mb_map = _load_multibagger_map(root=root)
        _mb_row = _mb_map.get(sym_exact)
        out["multibagger_and_price_needs"] = (
            {"available": True, **_multibagger_row_brief(_mb_row)}
            if _mb_row is not None
            else {"available": False}
        )
    except Exception:
        out["multibagger_and_price_needs"] = {"available": False}
    return _sanitize(out)


# ===================================================================== TOOL 3
def get_market_regime(*, root: str = ".") -> dict:
    """Unified macro read: Dual-MaxAlpha breadth, canonical V3-Cycle throttle, V3-Lean VIX, and sector leadership."""
    tf_snap = _load_json_cached(os.path.join(root, "data", "tf_max_alpha_snapshot.json")) or {}
    v3l_snap = _load_json_cached(os.path.join(root, "data", "v3_lean_snapshot.json")) or {}
    v3c_snap = _load_json_cached(os.path.join(root, "data", "v3_cycle_snapshot.json")) or {}
    cp_df, cp_meta = _load_canonical_cycle_pulse(root=root)
    mood_df = _load_csv_cached(os.path.join(root, "data", "market_mood_history.csv"))

    top5_list, hard_exit_list, start_list, soft_trim_list = [], [], [], []
    clean_count_cp = None
    if not cp_df.empty and "industry" in cp_df.columns:
        rk = pd.to_numeric(cp_df.get("v3_rank"), errors="coerce")
        top5_list = cp_df.loc[rk.notna() & (rk <= 5)].sort_values("v3_rank")["industry"].tolist()
        hard_exit_list = cp_df.loc[cp_df.get("v3_state") == "HARD_EXIT", "industry"].tolist()
        start_list = cp_df.loc[cp_df.get("v3_state") == "START_v3", "industry"].tolist()
        soft_trim_list = cp_df.loc[cp_df.get("v3_state") == "SOFT_TRIM_50%", "industry"].tolist()
        clean_count_cp = int(cp_df.get("v3_state").isin(["CLEAN_STAGE2", "START_v3"]).sum())

    mood_latest = {}
    if not mood_df.empty:
        m0 = mood_df.iloc[-1]
        mood_latest = {k: m0.get(k) for k in ("date", "avg_trend_score", "pct_bullish", "regime") if k in mood_df.columns}

    canon_thr = tf_snap.get("g4c_throttle_pct") if tf_snap.get("g4c_throttle_pct") is not None else cp_meta.get("throttle_pct")
    canon_reg = tf_snap.get("g4c_regime") or cp_meta.get("regime")
    canon_rot = tf_snap.get("g4c_rot_6m") if tf_snap.get("g4c_rot_6m") is not None else cp_meta.get("rot_6m")
    canon_clean = clean_count_cp if clean_count_cp is not None else tf_snap.get("clean_sectors_count")

    return _sanitize({
        "as_of": tf_snap.get("as_of") or v3l_snap.get("as_of") or cp_meta.get("as_of") or "",
        "dual_max_alpha": tf_snap.get("dual_allocation") or {},
        "g4c_v3_cycle_shield": {
            "regime": canon_reg,
            "throttle_pct": canon_thr,
            "rot_6m": canon_rot,
            "clean_sectors_count": canon_clean,
            "g4c_eligible_count": tf_snap.get("g4c_eligible_count"),
            "tf_eligible_count": tf_snap.get("eligible_count"),
            "pulse_source": cp_meta.get("pulse_source"),
        },
        "v3_lean_market_state": v3l_snap.get("market_state") or {},
        "v3_cycle_book_throttle": {
            "regime": (v3c_snap.get("market_state") or {}).get("regime") or canon_reg,
            "throttle_pct": (v3c_snap.get("market_state") or {}).get("throttle_pct") if (v3c_snap.get("market_state") or {}).get("throttle_pct") is not None else canon_thr,
            "rot_6m": (v3c_snap.get("market_state") or {}).get("rot_6m", canon_rot),
            "active_sectors": v3c_snap.get("active_sectors") or [],
        },
        "market_mood": mood_latest,
        "sector_pulse_summary": {
            "pulse_source": cp_meta.get("pulse_source"),
            "regime": cp_meta.get("regime"),
            "throttle_pct": cp_meta.get("throttle_pct"),
            "rot_6m": cp_meta.get("rot_6m"),
            "clean_sectors_count": canon_clean,
            "top5_sectors": top5_list or tf_snap.get("top5_sectors") or [],
            "start_v3_sectors": start_list,
            "soft_trim_sectors": soft_trim_list,
            "hard_exit_count": len(hard_exit_list),
            "hard_exit_sectors": hard_exit_list,
        },
    })


# ===================================================================== TOOL 4
def get_model_books(book: str = "all", *, root: str = ".") -> dict:
    """Return live NAV, holdings, queues, and top-ranked candidates for frozen forward model books."""
    b = str(book or "all").strip().lower()
    tf_snap = _load_json_cached(os.path.join(root, "data", "tf_max_alpha_snapshot.json")) or {}
    v3l_snap = _load_json_cached(os.path.join(root, "data", "v3_lean_snapshot.json")) or {}
    v3c_snap = _load_json_cached(os.path.join(root, "data", "v3_cycle_snapshot.json")) or {}
    dna_snap = _load_json_cached(os.path.join(root, "data", "dna3_portfolio_snapshot.json")) or {}
    sh_snap = _load_json_cached(os.path.join(root, "data", "wfv3_nextgen_snapshot.json")) or {}

    out: Dict[str, Any] = {}
    if b in ("all", "g4c", "g4c_shielded"):
        out["g4c_shielded"] = {
            "as_of": tf_snap.get("as_of"),
            "rule_hash": tf_snap.get("g4c_rule_hash"),
            "nav": tf_snap.get("g4c_nav"),
            "return_pct": tf_snap.get("g4c_return_pct"),
            "equity_pct": tf_snap.get("g4c_equity_pct"),
            "cash_pct": tf_snap.get("g4c_cash_pct"),
            "throttle_pct": tf_snap.get("g4c_throttle_pct"),
            "regime": tf_snap.get("g4c_regime"),
            "eligible_count": tf_snap.get("g4c_eligible_count"),
            "holdings": tf_snap.get("g4c_holdings") or [],
            "action_queue": tf_snap.get("g4c_action_queue") or [],
            "top_15": (tf_snap.get("g4c_top_ranked") or [])[:15],
        }
    if b in ("all", "tf", "tf_max_alpha"):
        out["tf_max_alpha"] = {
            "as_of": tf_snap.get("as_of"),
            "rule_hash": tf_snap.get("rule_hash"),
            "nav": tf_snap.get("tf_nav"),
            "return_pct": tf_snap.get("tf_return_pct"),
            "equity_pct": tf_snap.get("equity_pct"),
            "cash_pct": tf_snap.get("cash_pct"),
            "eligible_count": tf_snap.get("eligible_count"),
            "dual_allocation": tf_snap.get("dual_allocation"),
            "holdings": tf_snap.get("holdings") or [],
            "action_queue": tf_snap.get("action_queue") or [],
            "top_15": (tf_snap.get("top_ranked") or [])[:15],
        }
    if b in ("all", "v3_lean", "v3l"):
        out["v3_lean"] = {
            "as_of": v3l_snap.get("as_of"),
            "rule_hash": v3l_snap.get("rule_hash"),
            "nav": v3l_snap.get("v3b_nav"),
            "return_pct": v3l_snap.get("v3b_return_pct"),
            "equity_pct": v3l_snap.get("equity_pct"),
            "cash_pct": v3l_snap.get("cash_pct"),
            "holdings_count": v3l_snap.get("holdings_count"),
            "holdings": (v3l_snap.get("holdings") or [])[:20],
            "action_queue": v3l_snap.get("action_queue") or [],
            "leaderboard_top25": (v3l_snap.get("leaderboard_top25") or [])[:25],
        }
    if b in ("all", "v3_cycle", "v3c"):
        v3c_nav = v3c_snap.get("cycle_stock_nav") if v3c_snap.get("cycle_stock_nav") is not None else v3c_snap.get("nav")
        v3c_ret = v3c_snap.get("cycle_stock_return_pct") if v3c_snap.get("cycle_stock_return_pct") is not None else v3c_snap.get("return_pct")
        out["v3_cycle"] = {
            "as_of": v3c_snap.get("as_of"),
            "rule_hash": v3c_snap.get("rule_hash"),
            "nav": v3c_nav,
            "return_pct": v3c_ret,
            "cycle_ew_nav": v3c_snap.get("cycle_ew_nav"),
            "cycle_ew_return_pct": v3c_snap.get("cycle_ew_return_pct"),
            "equity_pct": v3c_snap.get("equity_pct"),
            "cash_pct": v3c_snap.get("cash_pct"),
            "active_sectors": v3c_snap.get("active_sectors") or [],
            "holdings": (v3c_snap.get("holdings") or [])[:20],
            "action_queue": v3c_snap.get("action_queue") or [],
            "top_sectors": v3c_snap.get("top_sectors") or [],
        }
    if b in ("all", "optcomp", "optcomp_v22", "dna3"):
        raw_h = dna_snap.get("holdings") or []
        if isinstance(raw_h, dict):
            dna_holds = [{"symbol": _norm_sym(k), **(v if isinstance(v, dict) else {"value": v})} for k, v in raw_h.items()]
        else:
            dna_holds = list(raw_h)
        out["optcomp_v22"] = {
            "as_of": dna_snap.get("date") or dna_snap.get("as_of"),
            "nav": dna_snap.get("equity") or dna_snap.get("portfolio_value"),
            "return_pct": dna_snap.get("return_pct"),
            "regime": dna_snap.get("regime"),
            "holdings_count": len(dna_holds),
            "holdings": dna_holds[:20],
        }
    if b in ("all", "wfv3_nextgen", "nextgen", "shadow"):
        out["wfv3_nextgen_shadow"] = {
            "mode": "SHADOW_PAPER_TEST",
            "as_of": sh_snap.get("as_of"),
            "rule_hash": sh_snap.get("rule_hash"),
            "sessions_live": sh_snap.get("sessions_live"),
            "nav": sh_snap.get("nav"),
            "return_pct": sh_snap.get("return_pct"),
            "equity_pct": sh_snap.get("equity_pct"),
            "cash_pct": sh_snap.get("cash_pct"),
            "throttle_pct": sh_snap.get("throttle_pct"),
            "eligible_count": sh_snap.get("eligible_count"),
            "holdings": sh_snap.get("holdings") or [],
            "action_queue": sh_snap.get("action_queue") or [],
            "top_15": (sh_snap.get("top_ranked") or [])[:15],
        }
    sb_snap = _load_json_cached(os.path.join(root, "data", "simba_books_snapshot.json")) or {}
    if sb_snap:
        if b in ("all", "simba_v2", "simba"):
            v2b = sb_snap.get("v2_backtested") or {}
            out["simba_v2_book"] = {
                "as_of": sb_snap.get("as_of"),
                "inception_date": sb_snap.get("inception_date"),
                "nav": v2b.get("nav"),
                "return_pct": v2b.get("return_pct"),
                "cagr_pct": v2b.get("cagr_pct"),
                "max_dd_pct": v2b.get("max_dd_pct"),
                "sharpe": v2b.get("sharpe"),
                "win_rate_pct": v2b.get("win_rate_pct"),
                "cash_pct": v2b.get("cash_pct"),
                "holdings_count": v2b.get("holdings_count"),
                "holdings": v2b.get("holdings") or [],
                "nifty_50": sb_snap.get("nifty_50"),
                "overlap_symbols": sb_snap.get("overlap_symbols") or [],
            }
        if b in ("all", "simba_v1", "simba"):
            v1b = sb_snap.get("v1_classic") or {}
            out["simba_v1_book"] = {
                "as_of": sb_snap.get("as_of"),
                "inception_date": sb_snap.get("inception_date"),
                "nav": v1b.get("nav"),
                "return_pct": v1b.get("return_pct"),
                "cagr_pct": v1b.get("cagr_pct"),
                "max_dd_pct": v1b.get("max_dd_pct"),
                "sharpe": v1b.get("sharpe"),
                "win_rate_pct": v1b.get("win_rate_pct"),
                "cash_pct": v1b.get("cash_pct"),
                "holdings_count": v1b.get("holdings_count"),
                "holdings": v1b.get("holdings") or [],
                "nifty_50": sb_snap.get("nifty_50"),
                "overlap_symbols": sb_snap.get("overlap_symbols") or [],
            }
    return _sanitize(out)


# ===================================================================== TOOL 5
def get_sub_industry_cycle(
    industry: Optional[str] = None,
    state: Optional[str] = None,
    top_n: int = 20,
    *,
    root: str = ".",
) -> dict:
    """Query canonical V3_A Clean56 sub-industry cycle states, EW4 leadership ranks, and leading stocks in a sector."""
    cp_df, cp_meta = _load_canonical_cycle_pulse(root=root)
    if cp_df.empty:
        return {"error": "Sub-industry cycle pulse CSV not available."}

    work = cp_df.copy()
    if state:
        st_u = str(state).strip().upper()
        if st_u == "CLEAN":
            work = work[work["v3_state"].isin(["CLEAN_STAGE2", "START_v3"])]
        else:
            work = work[work["v3_state"].astype(str).str.upper() == st_u]
    if industry:
        q = str(industry).strip().lower()
        work = work[work["industry"].astype(str).str.lower().str.contains(q, regex=False)]

    work = work.sort_values(["v3_rank", "v3_ew4_score"], ascending=[True, False], na_position="last")
    lim = max(1, min(int(top_n or 20), 60))
    cols = [c for c in ("v3_rank", "industry", "v3_state", "v3_tier_label", "n_liq", "b50", "b200", "dist_dma200", "rs_63", "comp_rs", "signed_dacc", "v3_ew4_score", "v3_crash_shield") if c in work.columns]
    sectors = work[cols].head(lim).to_dict("records")

    leaders = []
    if industry and sectors:
        df, _ = _enriched_universe(root=root)
        if not df.empty:
            matched_inds = {s["industry"] for s in sectors}
            sub = df[df["_industry"].isin(matched_inds) & (df["_med_turn_cr"].fillna(0) >= 2.0)].copy()
            sub = sub.sort_values(["_g4c_elig_now", "rs_3m"], ascending=[False, False], na_position="last")
            leaders = [_row_summary(sub.iloc[i]) for i in range(min(len(sub), 12))]

    return _sanitize({
        "as_of": cp_meta.get("as_of") or "",
        "pulse_source": cp_meta.get("pulse_source"),
        "regime": cp_meta.get("regime"),
        "throttle_pct": cp_meta.get("throttle_pct"),
        "rot_6m": cp_meta.get("rot_6m"),
        "matched_sectors": len(work),
        "sectors": sectors,
        "sector_leaders": leaders,
    })


# ===================================================================== TOOL 6
def get_scans_and_breakouts(
    scan_type: str = "all",
    max_sessions_ago: int = 10,
    limit: int = 15,
    *,
    root: str = ".",
) -> dict:
    """Return latest Breakout Log hits, Multi-Engine Consensus (Agreement), Earnings Inflection, and SIMBA VCP setups."""
    st_q = str(scan_type or "all").strip().lower()
    lim = max(1, min(int(limit or 15), 35))
    out: Dict[str, Any] = {}

    if st_q in ("all", "breakouts", "breakout"):
        bo = _load_csv_cached(os.path.join(root, "data", "breakout_log.csv"))
        if not bo.empty:
            if "sessions_since" in bo.columns:
                bo = bo[pd.to_numeric(bo["sessions_since"], errors="coerce").fillna(999) <= int(max_sessions_ago)]
            bo = bo.sort_values(["breakout_date", "vol_x"], ascending=[False, False], na_position="last")
            cols = [c for c in ("breakout_date", "ticker", "name", "kind", "vol_x", "gate1", "held", "size_tier", "signal_price", "current_price", "return_pct", "sessions_since") if c in bo.columns]
            out["breakouts"] = bo[cols].head(lim).to_dict("records")

    if st_q in ("all", "consensus", "agreement"):
        cs = _load_csv_cached(os.path.join(root, "data", "consensus_log.csv"))
        if not cs.empty:
            if "active" in cs.columns:
                cs = cs[cs["active"].astype(str).str.lower().isin(["true", "1"])]
            cs = cs.sort_values(["votes", "simba_score"], ascending=[False, False], na_position="last")
            cols = [c for c in ("ticker", "name", "votes", "max_votes", "simba_grade", "simba_score", "signal_price", "current_price", "return_pct", "excess_pct") if c in cs.columns]
            out["consensus_agreement"] = cs[cols].head(lim).to_dict("records")

    if st_q in ("all", "earnings_inflection", "ei"):
        ei_res = screen_stocks(stage=2, earnings_inflection=True, min_turn_cr=5.0, limit=lim, root=root)
        out["earnings_inflection"] = ei_res.get("results", [])

    if st_q in ("all", "simba", "simba_v2", "vcp"):
        vcp_res = screen_stocks(stage=2, setup="vcp_dryup", min_turn_cr=5.0, limit=lim, root=root)
        out["simba_vcp_dryup"] = vcp_res.get("results", [])
        # Also return live SIMBA v2 (G-Core + MTF3 + VCP+S2+MTF3) leaderboard
        try:
            from utils import simba as _SB
            df_u, _asof = _enriched_universe(root=root)
            if not df_u.empty and "simba_stage" in df_u.columns:
                sb_df = _SB.score_table_v2(df_u, {"regime": "NORMAL BULL"})
                if not sb_df.empty:
                    sb_df = sb_df[sb_df["caution_v2"] < 3].sort_values(
                        ["vcp_s2_mtf3", "g_core", "score"], ascending=[False, False, False]
                    ).head(lim)
                    out["simba_v2_top"] = [
                        {
                            "symbol": _norm_sym(rr.get("ticker")),
                            "name": rr.get("name", ""),
                            "score_v2": int(rr.get("score") or 0),
                            "tech_score_v2": int(rr.get("tech_score") or 0),
                            "grade_v2": rr.get("grade"),
                            "g_core": bool(rr.get("g_core")),
                            "vcp_s2_mtf3": bool(rr.get("vcp_s2_mtf3")),
                            "mtf": int(rr.get("simba_mtf") or 0),
                            "mach_10d": bool(rr.get("mach_10d")),
                            "caution_v2": int(rr.get("caution_v2") or 0),
                            "simba_tags": rr.get("simba_tags_str", ""),
                            "gates": rr.get("gates", ""),
                        }
                        for _, rr in sb_df.iterrows()
                    ]
        except Exception:
            pass

    if st_q in ("dma50_huggers", "huggers", "50dma_hug"):
        try:
            from utils import dma50_hugger as _DH
            hdf = _DH.scan_dma50_huggers(root=root, clean_only=False)
            if not hdf.empty:
                cols_h = [
                    "sym", "name", "pattern", "sim_score", "px", "d50", "d200", "d52wh",
                    "spread_50_200", "slope_200_60d", "hug_5_pct", "crosses_50", "box_rng",
                    "undercut_200", "min_vs_200", "vol_ratio", "industry", "v3_state",
                    "fx_state", "simba_g_core", "simba_mtf", "simba_tags",
                    "sales_yoy", "pat_yoy", "ei_grade", "val_rating",
                ]
                out["dma50_huggers"] = hdf[[c for c in cols_h if c in hdf.columns]].head(lim).to_dict("records")
            else:
                out["dma50_huggers"] = []
        except Exception:
            out["dma50_huggers"] = []

    if st_q in ("smooth_core", "smooth", "core_score"):
        try:
            from utils import smooth_core as _SC
            sdf = _SC.scan_smooth_core(root=root, clean_only=False, skip_far_overhang=False)
            if not sdf.empty:
                cols_s = [
                    "sym", "name", "core_score", "px", "ret_6m", "trend_eff", "resid_mom",
                    "dist_3yh_pct", "clv_50d", "days_since_52wh", "cfo_pat",
                    "industry", "v3_state", "fx_supply", "skip_reason", "simba_tags",
                    "sales_yoy", "pat_yoy", "ei_grade", "val_rating",
                ]
                out["smooth_core"] = sdf[[c for c in cols_s if c in sdf.columns]].head(lim).to_dict("records")
            else:
                out["smooth_core"] = []
        except Exception:
            out["smooth_core"] = []

    if st_q in ("b2b_volume", "b2b", "back_to_back_volume"):
        try:
            from utils import b2b_volume as _B2B
            _lb_b2b = max(1, min(int(max_sessions_ago), 20))
            bdf = _B2B.scan_b2b_volume(root=root, qualified_only=False, include_single_day=True, lookback_bars=_lb_b2b)
            if not bdf.empty:
                cols_b = [
                    "sym", "name", "bucket", "sweet_spot", "run_len", "sessions_ago", "run_gain_pct",
                    "avg_vol_mult", "max_vol_mult", "avg_clv", "px", "d50", "d200", "d52wh",
                    "industry", "v3_state", "simba_tags", "sales_yoy", "pat_yoy", "ei_grade", "val_rating",
                ]
                out["b2b_volume"] = bdf[[c for c in cols_b if c in bdf.columns]].head(lim).to_dict("records")
            else:
                out["b2b_volume"] = []
        except Exception:
            out["b2b_volume"] = []

    if st_q in ("multibagger", "steady_climber", "hidden_margin", "cash_snap"):
        _mb_pat = "all" if st_q == "multibagger" else st_q
        out["multibagger"] = get_multibagger_screen(pattern=_mb_pat, limit=lim, root=root)

    return _sanitize(out)


# ===================================================================== MULTIBAGGER HELPERS & TOOL 13
_MB_WATCH_COLS = ("recovering", "held_jump", "quiet_leader", "two_big_days", "cash_snap")


def _mb_bool(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return str(val or "").strip().lower() in ("true", "1", "yes")


def _mb_bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[col].map(_mb_bool).astype(bool)


def _load_multibagger_map(root: str = ".") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    mb = _load_csv_cached(os.path.join(root, "data", "multibagger_latest.csv"))
    if mb.empty or "ticker" not in mb.columns:
        return pd.DataFrame(), {}
    d = mb.copy()
    d["_sym"] = d["ticker"].map(_norm_sym)
    d = d[d["_sym"] != ""].drop_duplicates("_sym", keep="first")
    by_sym = {str(r["_sym"]): r for _, r in d.iterrows()}
    return d, by_sym


def _multibagger_row_brief(row: Any) -> Dict[str, Any]:
    return {
        "which": "" if pd.isna(row.get("which")) else str(row.get("which") or ""),
        "steady": _mb_bool(row.get("steady")),
        "hidden": _mb_bool(row.get("hidden")),
        "cash_snap": _mb_bool(row.get("cash_snap")),
        "steps": int(pd.to_numeric(row.get("steps"), errors="coerce") or 0),
        "missing": "" if pd.isna(row.get("missing")) else str(row.get("missing") or ""),
        "smooth_rank": row.get("smooth_rank"),
        "sales_yoy": row.get("sales_yoy"),
        "margin_chg": row.get("margin_chg"),
        "op_year": row.get("op_year"),
        "margin_year": row.get("margin_year"),
        "roce_chg": row.get("roce_chg"),
        "cfo_op_2y": row.get("cfo_op_2y"),
        "ccc_chg": row.get("ccc_chg"),
        "pe": row.get("pe"),
        "need_cagr": row.get("need_cagr"),
        "need_tier": "" if pd.isna(row.get("need_tier")) else str(row.get("need_tier") or ""),
        "vs_200d": row.get("vs_200d"),
    }


def get_multibagger_screen(
    pattern: str = "all",
    symbols: Optional[Any] = None,
    above_200dma: bool = False,
    min_turn_cr: float = 2.0,
    max_mcap_cr: Optional[float] = None,
    industry: Optional[str] = None,
    limit: int = 25,
    *,
    root: str = ".",
) -> dict:
    """Query cached Multibagger screen (Steady Climber, Hidden Margin, Watch patterns incl. Cash & WC snap) & 'What must be true' expectations."""
    d, _ = _load_multibagger_map(root=root)
    if d.empty:
        return {"error": "Multibagger snapshot (data/multibagger_latest.csv) not available."}

    as_of = str(d["as_of"].max()) if "as_of" in d.columns else ""
    total_checked = int(len(d))
    pat_q = str(pattern or "all").strip().lower()
    lim = max(1, min(int(limit or 25), 100))

    b_steady = _mb_bool_series(d, "steady")
    b_hidden = _mb_bool_series(d, "hidden")
    b_cash = _mb_bool_series(d, "cash_snap")
    b_rec = _mb_bool_series(d, "recovering")
    b_jump = _mb_bool_series(d, "held_jump")
    b_quiet = _mb_bool_series(d, "quiet_leader")
    b_big = _mb_bool_series(d, "two_big_days")
    steps_s = pd.to_numeric(d["steps"], errors="coerce").fillna(0) if "steps" in d.columns else pd.Series(0, index=d.index)
    pats_s = pd.to_numeric(d["patterns"], errors="coerce").fillna(0) if "patterns" in d.columns else pd.Series(0, index=d.index)

    counts = {
        "steady": int(b_steady.sum()),
        "hidden": int(b_hidden.sum()),
        "one_test_short": int(((steps_s == 2) & ~b_steady).sum()),
        "cash_snap": int(b_cash.sum()),
        "recovering": int(b_rec.sum()),
        "held_jump": int(b_jump.sum()),
        "quiet_leader": int(b_quiet.sum()),
        "two_big_days": int(b_big.sum()),
    }

    def _pat_mask(p_key: str) -> pd.Series:
        if p_key in ("steady", "steady_climber"):
            return b_steady
        if p_key in ("hidden", "hidden_margin"):
            return b_hidden
        if p_key in ("near", "one_test_short"):
            return (steps_s == 2) & ~b_steady
        if p_key == "watch":
            return b_rec | b_jump | b_quiet | b_big | b_cash
        if p_key == "cash_snap":
            return b_cash
        if p_key == "recovering":
            return b_rec
        if p_key == "held_jump":
            return b_jump
        if p_key == "quiet_leader":
            return b_quiet
        if p_key == "two_big_days":
            return b_big
        if p_key == "any":
            return pats_s > 0
        return b_steady | b_hidden

    not_found: List[str] = []
    sym_mode = False
    if symbols is not None:
        if isinstance(symbols, str):
            raw_list = [s.strip() for s in symbols.replace("\n", ",").split(",") if s.strip()]
        elif isinstance(symbols, (list, tuple)):
            raw_list = [str(s).strip() for s in symbols if str(s).strip()]
        else:
            raw_list = []
        clean_syms = list(dict.fromkeys(_norm_sym(s) for s in raw_list if _norm_sym(s)))
        if clean_syms:
            sym_mode = True
            present = set(d["_sym"].tolist())
            not_found = [s for s in clean_syms if s not in present]
            mask = d["_sym"].isin(clean_syms)
            if pat_q != "all":
                mask = mask & _pat_mask(pat_q)
            sub = d[mask].copy()
        else:
            sub = d[_pat_mask(pat_q)].copy()
    else:
        sub = d[_pat_mask(pat_q)].copy()
        if min_turn_cr is not None and "turn_cr" in sub.columns:
            sub = sub[pd.to_numeric(sub["turn_cr"], errors="coerce").fillna(0) >= float(min_turn_cr)]
        if max_mcap_cr is not None and "mcap_cr" in sub.columns:
            sub = sub[pd.to_numeric(sub["mcap_cr"], errors="coerce") <= float(max_mcap_cr)]
        if industry and "industry" in sub.columns:
            iq = str(industry).strip().lower()
            sub = sub[sub["industry"].astype(str).str.lower().str.contains(iq, na=False)]
        if above_200dma and "vs_200d" in sub.columns:
            sub = sub[pd.to_numeric(sub["vs_200d"], errors="coerce") > 0]

    sub = sub.assign(
        _s_steady=_mb_bool_series(sub, "steady").astype(int),
        _s_hidden=_mb_bool_series(sub, "hidden").astype(int),
        _s_pats=pd.to_numeric(sub["patterns"], errors="coerce").fillna(0) if "patterns" in sub.columns else 0,
        _s_steps=pd.to_numeric(sub["steps"], errors="coerce").fillna(0) if "steps" in sub.columns else 0,
        _s_sm=pd.to_numeric(sub["smooth_rank"], errors="coerce").fillna(-1) if "smooth_rank" in sub.columns else -1,
    ).sort_values(["_s_steady", "_s_hidden", "_s_pats", "_s_steps", "_s_sm"], ascending=False)

    matched_count = int(len(sub))
    cap = max(lim, matched_count) if sym_mode else lim

    # Enrich with v3_state and val_rating from valuation_snapshot.csv
    vs = _load_csv_cached(os.path.join(root, "data", "valuation_snapshot.csv"))
    v3_map: Dict[str, str] = {}
    vr_map: Dict[str, str] = {}
    if not vs.empty and "ticker" in vs.columns:
        vs_s = vs["ticker"].map(_norm_sym)
        if "v3_state" in vs.columns:
            v3_map = dict(zip(vs_s, vs["v3_state"].fillna("").astype(str)))
        if "rating" in vs.columns:
            vr_map = dict(zip(vs_s, vs["rating"].fillna("").astype(str)))

    results = []
    for _, row in sub.head(cap).iterrows():
        sym = str(row["_sym"])
        results.append({
            "symbol": sym,
            "name": "" if pd.isna(row.get("name")) else str(row.get("name") or ""),
            "industry": "" if pd.isna(row.get("industry")) else str(row.get("industry") or ""),
            "close": row.get("close"),
            "mcap_cr": row.get("mcap_cr"),
            "turn_cr": row.get("turn_cr"),
            "ret_6m": row.get("ret_6m"),
            "v3_state": v3_map.get(sym, ""),
            "val_rating": vr_map.get(sym, ""),
            **_multibagger_row_brief(row),
        })

    # Live record summary from multibagger_log.csv
    log_df = _load_csv_cached(os.path.join(root, "data", "multibagger_log.csv"))
    live_summary: Dict[str, Any] = {"since": "", "total_logged": 0, "by_pattern": {}}
    if not log_df.empty and "pattern" in log_df.columns:
        live_summary = {
            "since": str(log_df["signal_date"].min()) if "signal_date" in log_df.columns else "",
            "total_logged": int(len(log_df)),
            "by_pattern": {str(k): int(v) for k, v in log_df["pattern"].value_counts().items()},
        }

    payload: Dict[str, Any] = {
        "as_of": as_of,
        "total_checked": total_checked,
        "pattern_filter": pat_q,
        "counts": counts,
        "matched_count": matched_count,
        "returned_count": len(results),
        "results": results,
        "live_record_summary": live_summary,
    }
    if sym_mode:
        payload["not_found"] = not_found
    return _sanitize(payload)


# ===================================================================== TOOL 7
def audit_portfolio(symbols: Any, *, root: str = ".") -> dict:
    """Audit any list of NSE stock symbols (e.g. from Kite MCP or Dhan) against Stage-2, 50/200-DMA, EI, V3-Cycle, and G4c."""
    if isinstance(symbols, str):
        raw_list = [s.strip() for s in symbols.replace("\n", ",").split(",") if s.strip()]
    elif isinstance(symbols, (list, tuple)):
        raw_list = [str(s).strip() for s in symbols if str(s).strip()]
    else:
        return {"error": "Pass symbols as a list of NSE tickers or comma-separated string."}

    clean_syms = list(dict.fromkeys(_norm_sym(s) for s in raw_list if _norm_sym(s)))
    if not clean_syms:
        return {"error": "No valid stock symbols provided."}

    df, as_of = _enriched_universe(root=root)
    if df.empty:
        return {"error": "Market master cache not available."}

    idx = df.set_index("_sym", drop=False)
    present_syms = [sym for sym in clean_syms if sym in idx.index]
    ohlcv_map = _ohlcv_derived_metrics(present_syms, root=root, as_of=as_of)
    _, mb_map = _load_multibagger_map(root=root)

    rows = []
    missing = []
    counts = {
        "stage2": 0,
        "hard_exit_sector": 0,
        "ei_pass": 0,
        "g4c_eligible": 0,
        "below_50dma": 0,
        "below_200dma": 0,
        "below_fx_stop": 0,
        "technical_warning": 0,
        "multibagger_steady": 0,
        "multibagger_hidden": 0,
        "multibagger_watch": 0,
        "multibagger_one_short": 0,
    }

    for sym in clean_syms:
        if sym not in idx.index:
            missing.append(sym)
            continue
        r = idx.loc[sym]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        st = int(r["_stage"])
        v3s = str(r["_v3_state"])
        px = float(r["_px"]) if pd.notna(r["_px"]) else np.nan
        d50 = float(r["_dist_50dma"]) if pd.notna(r["_dist_50dma"]) else np.nan
        d200 = float(r["_dist_200dma"]) if pd.notna(r["_dist_200dma"]) else np.nan
        fx_stop = float(r["fx_stop"]) if pd.notna(r.get("fx_stop")) else np.nan
        fx_st = str(r.get("fx_state") or "").strip()
        ei_ok = bool(r["_ei_pit_pass"])
        g4_ok = bool(r["_g4c_elig_now"])

        below_fx_stop = bool(np.isfinite(px) and np.isfinite(fx_stop) and (px < fx_stop))
        below_50dma = bool(np.isfinite(d50) and (d50 < 0.0))
        bad_fx = fx_st in _BROKEN_FX_STATES
        tech_flags = []
        if below_fx_stop:
            tech_flags.append("BELOW_FX_STOP")
        if below_50dma:
            tech_flags.append("BELOW_50DMA")
        if bad_fx:
            tech_flags.append(f"FX_{fx_st.upper().replace(' ', '_')}")
        tech_broken = bool(tech_flags)

        if st == 2:
            counts["stage2"] += 1
        if v3s == "HARD_EXIT":
            counts["hard_exit_sector"] += 1
        if ei_ok:
            counts["ei_pass"] += 1
        if g4_ok:
            counts["g4c_eligible"] += 1
        if below_50dma:
            counts["below_50dma"] += 1
        if np.isfinite(d200) and d200 < 0:
            counts["below_200dma"] += 1
        if below_fx_stop:
            counts["below_fx_stop"] += 1
        if tech_broken:
            counts["technical_warning"] += 1

        # B6: Never grade broken holdings (close < fx_stop, < 50DMA, or VETO/FADE/BEAR anchor) as STRONG_HOLD
        if st == 4:
            grade = "BREAKDOWN_RISK (Stage 4)"
        elif below_fx_stop and (bad_fx or below_50dma):
            grade = "STOP_BREACHED (Review Exit)"
        elif tech_broken:
            if v3s == "HARD_EXIT":
                grade = "EXIT_WARN (HARD_EXIT + Technical Break)"
            elif below_fx_stop:
                grade = "STOP_BREACHED (Below fx_stop)"
            elif bad_fx:
                grade = f"TECH_WARN ({fx_st})"
            else:
                grade = "WATCH_BELOW_50DMA"
        elif g4_ok:
            grade = "STRONG_HOLD (G4c Clean)"
        elif st == 2 and v3s in ("CLEAN_STAGE2", "START_v3"):
            grade = "HOLD_CLEAN_STAGE2"
        elif st == 2 and v3s == "HARD_EXIT":
            grade = "SECTOR_WARN (HARD_EXIT)"
        elif st in (1, 3):
            grade = "WATCH_CHOPPY"
        else:
            grade = "BREAKDOWN_RISK (Stage 4)"

        item = _row_summary(r, ohlcv_extra=ohlcv_map.get(sym, {}))
        item["simba_vol_x"] = r.get("simba_vol_x")
        item["technical_flags"] = tech_flags
        item["audit_grade"] = grade
        mb_r = mb_map.get(sym)
        if mb_r is not None:
            mb_steady = _mb_bool(mb_r.get("steady"))
            mb_hidden = _mb_bool(mb_r.get("hidden"))
            mb_watch = any(_mb_bool(mb_r.get(c)) for c in _MB_WATCH_COLS)
            mb_steps = int(pd.to_numeric(mb_r.get("steps"), errors="coerce") or 0)
            if mb_steady:
                counts["multibagger_steady"] += 1
            if mb_hidden:
                counts["multibagger_hidden"] += 1
            if mb_watch:
                counts["multibagger_watch"] += 1
            if mb_steps == 2 and not mb_steady:
                counts["multibagger_one_short"] += 1
            item["multibagger_patterns"] = "" if pd.isna(mb_r.get("which")) else str(mb_r.get("which") or "")
            item["multibagger_steps"] = mb_steps
            item["multibagger_missing"] = "" if pd.isna(mb_r.get("missing")) else str(mb_r.get("missing") or "")
            item["need_5y_cagr_pct"] = mb_r.get("need_cagr")
            item["need_tier"] = "" if pd.isna(mb_r.get("need_tier")) else str(mb_r.get("need_tier") or "")
            item["cfo_op_2y"] = mb_r.get("cfo_op_2y")
        else:
            item["multibagger_patterns"] = ""
            item["multibagger_steps"] = None
            item["multibagger_missing"] = ""
            item["need_5y_cagr_pct"] = None
            item["need_tier"] = ""
            item["cfo_op_2y"] = None
        rows.append(item)

    return _sanitize({
        "as_of": as_of,
        "audited_count": len(rows),
        "not_in_equity_master": missing,
        "portfolio_health_summary": counts,
        "holdings_audit": rows,
    })


def _extract_reason_code(ev: Dict[str, Any]) -> str:
    """Extract canonical 15-code reason attribution tag from an event dict."""
    rc = str(ev.get("reason_code") or "").strip().upper()
    if rc in _JOURNAL_REASON_SET:
        return rc
    raw_tags = ev.get("tags") or ""
    if isinstance(raw_tags, (list, tuple)):
        tokens = [str(x).strip().upper() for x in raw_tags]
    else:
        tokens = [tok.strip().upper() for tok in str(raw_tags).replace("|", ",").replace(";", ",").replace(" ", ",").split(",") if tok.strip()]
    for tok in tokens:
        if tok in _JOURNAL_REASON_SET:
            return tok
    return "UNTAGGED"


def _load_journal_events(root: str = ".") -> Tuple[List[Dict[str, Any]], str]:
    """Load live trade_journal.json events via utils.trade_journal.events() with local + public alert-state fallbacks."""
    import time

    # 1. Primary: utils/trade_journal.py::events() (works when GITHUB_TOKEN configured, local file present, or monkeypatched)
    is_repo_root = os.path.exists(os.path.join(root, "utils", "trade_journal.py"))
    if is_repo_root or os.path.abspath(root) == os.path.abspath("."):
        try:
            from utils import trade_journal as tj
            evs = tj.events()
            if isinstance(evs, list) and len(evs) > 0:
                src = f"trade_journal.events({tj.STORE.last_source or 'store'})"
                return evs, src
        except Exception:
            pass

    # 2. Local JSON caches inside `root`
    local_json_paths = [
        os.path.join(root, "data", "trade_journal.json"),
        os.path.join(root, "trade_journal.json"),
        os.path.join(root, "data", ".alert_cache", "trade_journal.json"),
    ]
    for p in local_json_paths:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8-sig") as fh:
                    data = json.load(fh)
                if isinstance(data, list) and len(data) > 0:
                    return data, f"local_json:{os.path.basename(p)}"
            except Exception:
                continue

    # 3. Read-only public GitHub raw fetch of `alert-state:trade_journal.json` (stdlib urllib so tokenless/lightweight VM venv works without `requests`)
    if is_repo_root:
        ckey = "remote_journal:alert-state"
        now = time.time()
        hit = _CACHE.get(ckey)
        if hit and (now - hit[0]) < 300.0:
            return hit[1], "github_raw:alert-state:trade_journal.json"
        try:
            import urllib.request
            try:
                from utils import repo_store
                repo = repo_store.get_repo()
                branch = repo_store.get_alerts_branch()
            except Exception:
                repo = os.environ.get("GITHUB_REPO", "adi-git01/nifty-dashboard")
                branch = os.environ.get("ALERTS_BRANCH", "alert-state")
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/trade_journal.json"
            req = urllib.request.Request(url, headers={"User-Agent": "nifty-dashboard-mcp/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                if getattr(resp, "status", 200) == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, list) and len(data) > 0:
                        _CACHE[ckey] = (now, data)
                        return data, f"github_raw:{branch}:trade_journal.json"
        except Exception:
            pass

    return [], "none"


def _cohort_summary(t_df: pd.DataFrame, *, truncated_hold: bool = False) -> Dict[str, Any]:
    if t_df is None or t_df.empty:
        return {
            "closed": 0,
            "open": 0,
            "win_rate_pct": None,
            "avg_win_pct": None,
            "avg_loss_pct": None,
            "payoff_ratio": None,
            "expectancy_pct": None,
            "median_pct": None,
            "realized_pnl_rs": 0.0,
            "total_cost_rs": 0.0,
            "cap_weighted_return_pct": None,
            "avg_days": None,
            "hold_days_truncated": truncated_hold,
        }
    closed_df = t_df[t_df["status"] == "closed"]
    open_n = int((t_df["status"] == "open").sum())
    if closed_df.empty:
        return {
            "closed": 0,
            "open": open_n,
            "win_rate_pct": None,
            "avg_win_pct": None,
            "avg_loss_pct": None,
            "payoff_ratio": None,
            "expectancy_pct": None,
            "median_pct": None,
            "realized_pnl_rs": 0.0,
            "total_cost_rs": 0.0,
            "cap_weighted_return_pct": None,
            "avg_days": None,
            "hold_days_truncated": truncated_hold,
        }
    rets = pd.to_numeric(closed_df["return_pct"], errors="coerce").dropna()
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    pnl = pd.to_numeric(closed_df["pnl"], errors="coerce").dropna()
    costs = (pd.to_numeric(closed_df["qty"], errors="coerce") * pd.to_numeric(closed_df["entry_price"], errors="coerce")).dropna()
    tot_cost = float(costs.sum()) if len(costs) else 0.0
    tot_pnl = float(pnl.sum()) if len(pnl) else 0.0
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None
    payoff = (avg_win / abs(avg_loss)) if (avg_win is not None and avg_loss is not None and avg_loss != 0) else None
    days_s = pd.to_numeric(closed_df["days"], errors="coerce").dropna()
    return {
        "closed": int(len(closed_df)),
        "open": open_n,
        "win_rate_pct": float((rets > 0).mean() * 100.0) if len(rets) else None,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "payoff_ratio": payoff,
        "expectancy_pct": float(rets.mean()) if len(rets) else None,
        "median_pct": float(rets.median()) if len(rets) else None,
        "realized_pnl_rs": tot_pnl,
        "total_cost_rs": tot_cost,
        "cap_weighted_return_pct": (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else None,
        "avg_days": float(days_s.mean()) if len(days_s) else None,
        "hold_days_truncated": truncated_hold,
    }


def _fold_journal_trades(sorted_evs: List[Dict[str, Any]], prices: Dict[str, float]) -> pd.DataFrame:
    """Fold journal events into round-trip DataFrame via trade_journal.trades() with zero-dep fallback for minimal VM venvs."""
    try:
        from utils import trade_journal as tj
        return tj.trades(sorted_evs, prices=prices)
    except Exception:
        pass

    rows: List[Dict[str, Any]] = []
    cur: Dict[str, Dict[str, Any]] = {}

    def _close(t: str, c: Dict[str, Any], status: str) -> None:
        sold_q = c["sold_qty"]
        avg_in = c["cost"] / c["bought"] if c["bought"] else np.nan
        avg_out = c["proceeds"] / sold_q if sold_q else np.nan
        px = prices.get(t)
        ret = (avg_out / avg_in - 1.0) * 100.0 if status == "closed" and avg_in else ((px / avg_in - 1.0) * 100.0 if px and avg_in else np.nan)
        end = pd.Timestamp(c["exit_date"]) if status == "closed" else pd.Timestamp.today().normalize()
        row = {
            "trade_id": c["first"].get("id"),
            "ticker": t,
            "status": status,
            "entry_date": c["first"].get("date"),
            "exit_date": c["exit_date"] if status == "closed" else None,
            "days": int(max((end - pd.Timestamp(c["first"]["date"])).days, 0)) if c["first"].get("date") else None,
            "qty": c["bought"],
            "open_qty": c["qty"],
            "entry_price": avg_in,
            "exit_price": avg_out if sold_q else np.nan,
            "return_pct": ret,
            "pnl": (avg_out - avg_in) * sold_q if sold_q and avg_in else ((px - avg_in) * c["qty"] if px and avg_in else np.nan),
            "adds": c["adds"],
            "partial_exits": c["reduces"],
            "source": c["first"].get("source", ""),
            "tags": c["first"].get("tags", ""),
            "entry_event": c["first"].get("id"),
            "exit_event": (c["last_sell"] or {}).get("id"),
        }
        for k, v in (c["first"].get("metrics") or {}).items():
            row[f"entry_{k}"] = v
        for k, v in ((c["last_sell"] or {}).get("metrics") or {}).items():
            row[f"exit_{k}"] = v
        rows.append(row)

    for e in sorted_evs:
        t, a, q, p = e.get("ticker"), e.get("action"), float(e.get("qty") or 0), e.get("price")
        if a in ("BUY", "ADD"):
            c = cur.get(t)
            if c is None:
                c = cur[t] = dict(first=e, qty=0.0, bought=0.0, cost=0.0, sold_qty=0.0, proceeds=0.0, adds=0, reduces=0, last_sell=None, exit_date=None)
            else:
                c["adds"] += 1
            c["qty"] += q
            c["bought"] += q
            c["cost"] += q * float(p or 0)
        elif a == "VOID":
            cur.pop(t, None)
        elif a == "SPLIT" and t in cur and q > 0:
            for k in ("qty", "bought", "sold_qty"):
                cur[t][k] *= q
        elif a in ("REDUCE", "SELL") and t in cur:
            c = cur[t]
            q = min(q, c["qty"]) if a == "REDUCE" else c["qty"] if a == "SELL" else q
            c["qty"] -= q
            c["sold_qty"] += q
            c["proceeds"] += q * float(p or 0)
            c["last_sell"], c["exit_date"] = e, e.get("date")
            if a == "REDUCE":
                c["reduces"] += 1
            if c["qty"] <= 1e-9:
                _close(t, c, "closed")
                del cur[t]
    for t, c in cur.items():
        _close(t, c, "open")
    return pd.DataFrame(rows)


# ===================================================================== TOOL 8
def get_journal_insights(*, root: str = ".") -> dict:
    """Summarize live trade_journal.json metrics, LEGACY vs LIVE cohorts, N<100 ANECDOTAL guard, and 15-code attribution."""
    evs, src = _load_journal_events(root=root)
    if evs:
        # Map live closes for open-trade MTM pricing
        master, as_of = _load_master_cached(root=root)
        prices = {}
        if not master.empty:
            for tk, px in zip(master["ticker"].astype(str), master["_px"]):
                if pd.notna(px):
                    prices[tk] = float(px)

        sorted_evs = sorted(evs, key=lambda e: (str(e.get("date", "")), str(e.get("ts", ""))))
        T = _fold_journal_trades(sorted_evs, prices)

        # Cohort split: LEGACY ("before the journal") vs LIVE (post-journal)
        if not T.empty and "source" in T.columns:
            is_legacy = T["source"].astype(str).str.strip().str.lower() == "before the journal"
            T_legacy = T[is_legacy].copy()
            T_live = T[~is_legacy].copy()
        else:
            T_legacy = pd.DataFrame()
            T_live = pd.DataFrame()

        c_all = _cohort_summary(T, truncated_hold=bool(len(T_legacy) > 0))
        c_leg = _cohort_summary(T_legacy, truncated_hold=True)
        c_live = _cohort_summary(T_live, truncated_hold=False)

        n_closed = c_all["closed"]
        n_live_closed = c_live["closed"]
        if n_closed == 0:
            sample_status = "NO_CLOSED_TRADES"
        elif n_closed < 100:
            sample_status = "ANECDOTAL (N < 100)"
        else:
            sample_status = "STATISTICALLY_MEANINGFUL (N >= 100)"

        if n_live_closed == 0:
            live_sample_status = "NO_LIVE_CLOSED_TRADES"
        elif n_live_closed < 20:
            live_sample_status = "INSUFFICIENT_EVIDENCE (N < 20)"
        elif n_live_closed < 100:
            live_sample_status = "ANECDOTAL (N < 100)"
        else:
            live_sample_status = "STATISTICALLY_MEANINGFUL (N >= 100)"

        # 15-code reason attribution across events and closed round-trips
        ev_by_id = {str(e.get("id", "")): e for e in sorted_evs if e.get("id") is not None}
        event_code_counts: Dict[str, int] = {code: 0 for code in JOURNAL_REASON_CODES}
        event_code_counts["UNTAGGED"] = 0
        for e in sorted_evs:
            code = _extract_reason_code(e)
            event_code_counts[code] = event_code_counts.get(code, 0) + 1

        tagged_n = len(sorted_evs) - event_code_counts["UNTAGGED"]
        closed_df = T[T["status"] == "closed"].copy() if not T.empty else pd.DataFrame()
        by_reason: Dict[str, Dict[str, Any]] = {}
        closed_codes_map: Dict[str, List[pd.Series]] = {}
        if not closed_df.empty:
            for _, row in closed_df.iterrows():
                ex_ev = ev_by_id.get(str(row.get("exit_event", "")))
                en_ev = ev_by_id.get(str(row.get("entry_event", "")))
                ex_code = _extract_reason_code(ex_ev) if ex_ev else "UNTAGGED"
                en_code = _extract_reason_code(en_ev) if en_ev else "UNTAGGED"
                primary = ex_code if ex_code != "UNTAGGED" else en_code
                closed_codes_map.setdefault(primary, []).append(row)

        for code in list(JOURNAL_REASON_CODES) + ["UNTAGGED"]:
            rows_c = closed_codes_map.get(code, [])
            n_c = len(rows_c)
            if n_c > 0:
                cdf = pd.DataFrame(rows_c)
                rs = pd.to_numeric(cdf["return_pct"], errors="coerce").dropna()
                ps = pd.to_numeric(cdf["pnl"], errors="coerce").dropna()
                by_reason[code] = {
                    "n_events": event_code_counts.get(code, 0),
                    "n_closed": n_c,
                    "win_rate_pct": float((rs > 0).mean() * 100.0) if len(rs) else None,
                    "avg_return_pct": float(rs.mean()) if len(rs) else None,
                    "pnl_rs": float(ps.sum()) if len(ps) else 0.0,
                    "group_status": "INSUFFICIENT_GROUP_SIZE (N < 20)" if n_c < 20 else "VALID",
                }
            elif event_code_counts.get(code, 0) > 0:
                by_reason[code] = {
                    "n_events": event_code_counts[code],
                    "n_closed": 0,
                    "win_rate_pct": None,
                    "avg_return_pct": None,
                    "pnl_rs": 0.0,
                    "group_status": "INSUFFICIENT_GROUP_SIZE (N < 20)",
                }

        # Add discipline audit (PYRAMID_UP vs FLAT_ADD vs AVG_DOWN)
        cur_pos: Dict[str, Dict[str, float]] = {}
        pyramid_up_n = avg_down_n = flat_add_n = total_adds = 0
        for e in sorted_evs:
            tk = str(e.get("ticker") or "")
            act = str(e.get("action") or "").upper()
            q = float(e.get("qty") or 0.0)
            p = float(e.get("price") or 0.0)
            if act == "BUY":
                cur_pos[tk] = {"qty": q, "cost": q * p}
            elif act == "ADD":
                total_adds += 1
                pos = cur_pos.get(tk)
                if pos and pos["qty"] > 0 and p > 0:
                    avg_c = pos["cost"] / pos["qty"]
                    if p > avg_c * 1.005:
                        pyramid_up_n += 1
                    elif p < avg_c * 0.995:
                        avg_down_n += 1
                    else:
                        flat_add_n += 1
                    pos["qty"] += q
                    pos["cost"] += q * p
                else:
                    cur_pos[tk] = {"qty": q, "cost": q * p}
            elif act == "SPLIT" and tk in cur_pos and q > 0:
                cur_pos[tk]["qty"] *= q
            elif act in ("REDUCE", "SELL") and tk in cur_pos:
                pos = cur_pos[tk]
                rem_q = max(0.0, pos["qty"] - q) if act == "REDUCE" else 0.0
                if rem_q <= 1e-9:
                    cur_pos.pop(tk, None)
                else:
                    avg_c = pos["cost"] / max(pos["qty"], 1e-9)
                    pos["qty"] = rem_q
                    pos["cost"] = rem_q * avg_c
            elif act == "VOID":
                cur_pos.pop(tk, None)

        # Override & premature-exit audit
        override_events = event_code_counts.get("OVERRIDE", 0)
        premature_live_exits = 0
        if not T_live.empty and "exit_exit_rule_hit" in T_live.columns:
            lc = T_live[T_live["status"] == "closed"]
            premature_live_exits = int((lc["exit_exit_rule_hit"] == False).sum())  # noqa: E712

        return _sanitize({
            "source": src,
            "as_of": as_of,
            "total_events": len(sorted_evs),
            "sample_status": sample_status,
            "live_sample_status": live_sample_status,
            "min_group_size": 20,
            "closed_trades": c_all["closed"],
            "open_trades": c_all["open"],
            "win_rate_pct": c_all["win_rate_pct"],
            "avg_win_pct": c_all["avg_win_pct"],
            "avg_loss_pct": c_all["avg_loss_pct"],
            "payoff_ratio": c_all["payoff_ratio"],
            "expectancy_pct": c_all["expectancy_pct"],
            "median_pct": c_all["median_pct"],
            "realized_pnl_rs": c_all["realized_pnl_rs"],
            "cohorts": {
                "all": c_all,
                "legacy": c_leg,
                "live": c_live,
            },
            "reason_attribution": {
                "valid_reason_codes": list(JOURNAL_REASON_CODES),
                "tagged_events": tagged_n,
                "untagged_events": event_code_counts["UNTAGGED"],
                "tagged_event_rate_pct": (tagged_n / len(sorted_evs) * 100.0) if sorted_evs else 0.0,
                "by_reason_code": by_reason,
            },
            "override_audit": {
                "override_events": override_events,
                "override_rate_pct": (override_events / len(sorted_evs) * 100.0) if sorted_evs else 0.0,
                "premature_live_exits_without_rule_hit": premature_live_exits,
            },
            "add_discipline_audit": {
                "total_adds": total_adds,
                "pyramid_up_n": pyramid_up_n,
                "flat_add_n": flat_add_n,
                "avg_down_n": avg_down_n,
            },
        })

    # Legacy CSV fallback if no trade_journal.json available anywhere
    candidates = [
        os.path.join(root, "data", "trade_journal.csv"),
        os.path.join(root, "data", "journal_trades.csv"),
        os.path.join(root, "data", "user_trades.csv"),
    ]
    for p in candidates:
        df = _load_csv_cached(p)
        if not df.empty:
            pnl_col = next((c for c in ("pnl_pct", "return_pct", "ret_pct") if c in df.columns), None)
            if pnl_col:
                vals = pd.to_numeric(df[pnl_col], errors="coerce").dropna()
                if len(vals):
                    wins = vals[vals > 0]
                    losses = vals[vals <= 0]
                    n_v = int(len(vals))
                    return _sanitize({
                        "source": os.path.basename(p),
                        "sample_status": "ANECDOTAL (N < 100)" if n_v < 100 else "STATISTICALLY_MEANINGFUL (N >= 100)",
                        "closed_trades": n_v,
                        "win_rate_pct": float((vals > 0).mean() * 100.0),
                        "avg_win_pct": float(wins.mean()) if len(wins) else 0.0,
                        "avg_loss_pct": float(losses.mean()) if len(losses) else 0.0,
                        "expectancy_pct": float(vals.mean()),
                        "median_pct": float(vals.median()),
                    })
    return {
        "status": "no_journal_events_found",
        "sample_status": "NO_CLOSED_TRADES",
        "valid_reason_codes": list(JOURNAL_REASON_CODES),
        "note": "No trade_journal.json events or local CSV found. Record or sync trades in Portfolio Manager -> Journal first.",
    }


# ===================================================================== TOOL 9
def get_pattern_analogs(
    symbol: str,
    k: int = 8,
    since: Optional[str] = None,
    asof: Optional[str] = None,
    include_peers: bool = True,
    *,
    root: str = ".",
) -> dict:
    """Deterministic Pattern Lab read: active statistical situations, Own-Stock Past matches,
    Peer-Stock Past matches (same industry / liquid NSE), PIT earnings, FII+DII & Delivery flows,
    V3-Cycle sector state, and Sector-Adaptive Discretionary Exit Watch."""
    sym = _norm_sym(symbol)
    if not sym:
        return {"error": "Please provide a valid NSE symbol (e.g. SAREGAMA, MANORAMA, TDPOWERSYS)."}
    from utils import pattern_engine as PE
    res = PE.analyze_ticker(sym, k=max(3, min(15, int(k or 8))), since=since, asof=asof, include_peers=bool(include_peers), root=root)
    if "error" in res:
        return res
    d = res["d"]
    today = d.iloc[-1]
    an = res["analogs"]
    an_rows = []
    if an is not None and not an.empty:
        for r in an.itertuples():
            an_rows.append({
                "date": r.date.strftime("%Y-%m-%d"),
                "match_score": float(r.similarity),
                "dist_50dma_pct": round(float(r.d50) * 100, 1) if pd.notna(r.d50) else None,
                "dist_200dma_pct": round(float(r.d200) * 100, 1) if pd.notna(getattr(r, "d200", np.nan)) else None,
                "nifty_200dma_pct": round(float(r.nifty_d200) * 100, 1) if pd.notna(getattr(r, "nifty_d200", np.nan)) else None,
                "deliv_pct": round(float(r.deliv_pct), 1) if pd.notna(getattr(r, "deliv_pct", np.nan)) else None,
                "pit_pat_yoy_pct": round(float(r.pit_pat_yoy), 1) if pd.notna(getattr(r, "pit_pat_yoy", np.nan)) else None,
                "fii_dii_pct": round(float(r.fii_dii_pct), 1) if pd.notna(getattr(r, "fii_dii_pct", np.nan)) else None,
                "fwd_1m_pct": round(float(r.fwd21) * 100, 1) if pd.notna(r.fwd21) else None,
                "fwd_3m_pct": round(float(r.fwd63) * 100, 1) if pd.notna(r.fwd63) else None,
                "fwd_6m_pct": round(float(r.fwd126) * 100, 1) if pd.notna(r.fwd126) else None,
                "worst_dip_3m_pct": round(float(r.mae63) * 100, 1) if pd.notna(r.mae63) else None,
                "key_differences": r.key_differences,
            })
    flags_out = []
    for fl in res.get("flags") or []:
        u = fl.get("universe") or {}
        o = fl.get("own") or {}
        flags_out.append({
            "id": fl["id"],
            "name": fl["name"],
            "group": fl["group"],
            "plain_english_note": fl.get("note", ""),
            "universe_bucket": u.get("bucket"),
            "universe_n": u.get("n"),
            "universe_med_3m_pct": round(float(u["med_fwd63"]) * 100, 1) if pd.notna(u.get("med_fwd63")) else None,
            "universe_hit_3m_pct": round(float(u["hit63"]) * 100, 0) if pd.notna(u.get("hit63")) else None,
            "universe_reclaim50_20d_pct": round(float(u["x_reclaim50_20"]) * 100, 0) if pd.notna(u.get("x_reclaim50_20")) else None,
            "universe_lose200_63d_pct": round(float(u["x_lose200_63"]) * 100, 0) if pd.notna(u.get("x_lose200_63")) else None,
            "universe_hold_sup_21d_pct": round(float(u["x_hold_sup_21"]) * 100, 0) if pd.notna(u.get("x_hold_sup_21")) else None,
            "universe_break_res_21d_pct": round(float(u["x_break_res_21"]) * 100, 0) if pd.notna(u.get("x_break_res_21")) else None,
            "own_n": o.get("n", 0),
            "own_med_3m_pct": round(float(o["med_fwd63"]) * 100, 1) if pd.notna(o.get("med_fwd63")) else None,
        })
    s = res.get("summary") or {}
    peers = res.get("peer_twins") or {}
    return _sanitize({
        "symbol": res["symbol"],
        "as_of": res["asof"].strftime("%Y-%m-%d"),
        "cap_bucket": res["bucket"],
        "mcap_cr": res["mcap_cr"],
        "sector_info": res.get("sector_info"),
        "current_chart_and_flows": {
            "close": float(today["close"]),
            "ma50": float(today["ma50"]) if pd.notna(today["ma50"]) else None,
            "ma100": float(today["ma100"]) if pd.notna(today.get("ma100")) else None,
            "ma200": float(today["ma200"]) if pd.notna(today["ma200"]) else None,
            "high_52w": float(today["high252"]) if pd.notna(today["high252"]) else None,
            "dist_50dma_pct": round(float(today["d50"]) * 100, 1) if pd.notna(today["d50"]) else None,
            "dist_100dma_pct": round(float(today["d100"]) * 100, 1) if pd.notna(today.get("d100")) else None,
            "dist_200dma_pct": round(float(today["d200"]) * 100, 1) if pd.notna(today["d200"]) else None,
            "dist_52wh_pct": round(float(today["dd"]) * 100, 1) if pd.notna(today["dd"]) else None,
            "consec_below_100dma": int(today.get("consec_below_100", 0) or 0),
            "consec_below_200dma": int(today.get("consec_below_200", 0) or 0),
            "vol_comp_ratio": round(float(today["volcomp"]), 3) if pd.notna(today.get("volcomp")) else None,
            "climax_squat_warn": bool(today.get("climax_squat", False)),
            "deliv_pct": round(float(today["deliv_pct"]), 1) if pd.notna(today.get("deliv_pct")) else None,
            "rs63_pct": round(float(today["rs63"]) * 100, 1) if pd.notna(today.get("rs63")) else None,
        },
        "today_pit_fundamentals_and_flows": res.get("today_pit"),
        "support_resistance": res.get("sr_info"),
        "active_situation_flags": flags_out,
        "own_stock_past_summary": {
            "n": s.get("n", 0),
            "match_quality": (
                "NONE (no close historical match >=60 similarity in same trend & market regime)"
                if s.get("n", 0) == 0 else
                f"SPARSE ({s.get('n')} genuine match(es) >=60 similarity)"
                if s.get("n", 0) < 4 else
                f"SOLID ({s.get('n')} genuine matches >=60 similarity)"
            ),
            "matching_rules": "15 chart/trend/S&R/RS/volume/regime features (50/100/200-DMA + horizontal support/resistance shelves + Nifty); hard gates: similarity >= 60, same 200-DMA side, same Nifty bull/bear regime, >=42 sessions apart.",
            "med_1m_pct": round(float(s["med_fwd21"]) * 100, 1) if pd.notna(s.get("med_fwd21")) else None,
            "med_3m_pct": round(float(s["med_fwd63"]) * 100, 1) if pd.notna(s.get("med_fwd63")) else None,
            "med_6m_pct": round(float(s["med_fwd126"]) * 100, 1) if pd.notna(s.get("med_fwd126")) else None,
            "hit_3m_pct": round(float(s["hit63"]) * 100, 0) if pd.notna(s.get("hit63")) else None,
            "stock_own_norm_3m_pct": round(float(s["stock_base_fwd63"]) * 100, 1) if pd.notna(s.get("stock_base_fwd63")) else None,
            "worst_dip_3m_pct": round(float(s["worst_mae63"]) * 100, 1) if pd.notna(s.get("worst_mae63")) else None,
        },
        "own_stock_past_matches": an_rows,
        "peer_stocks_same_setup": {
            "pool": peers.get("pool"),
            "peer_window": peers.get("peer_window"),
            "n_twins": peers.get("n_twins", 0),
            "med_3m_pct": round(float(peers["med_fwd63"]) * 100, 1) if pd.notna(peers.get("med_fwd63")) else None,
            "med_6m_pct": round(float(peers["med_fwd126"]) * 100, 1) if pd.notna(peers.get("med_fwd126")) else None,
            "hit_3m_pct": round(float(peers["hit63"]) * 100, 0) if pd.notna(peers.get("hit63")) else None,
            "big_win_gt15_pct": round(float(peers["big_win_gt15"]) * 100, 0) if pd.notna(peers.get("big_win_gt15")) else None,
            "fail_lt_neg10_pct": round(float(peers["fail_lt_neg10"]) * 100, 0) if pd.notna(peers.get("fail_lt_neg10")) else None,
            "top_examples": peers.get("examples", [])[:6],
        },
    })


# ===================================================================== TOOL 10
def get_winner_radar(
    min_score: int = 2,
    archetype: Optional[str] = None,
    signal: Optional[str] = None,
    hide_climax: bool = True,
    limit: int = 20,
    *,
    root: str = ".",
) -> dict:
    """Query the Winner Archetype Radar (Tight Spring Coil / Sleeping-Sector #1 Leader / Big Delivery Jump /
    Qtr EI / OPM-CWIP) and live self-learning ledger performance."""
    from utils import winner_radar as WR
    latest_path = os.path.join(root, WR.RADAR_LATEST)
    if os.path.exists(latest_path):
        df = _load_csv_cached(latest_path)
    else:
        df, _ = WR.scan_universe(root=root)
    if df.empty:
        return {"status": "empty", "candidates": [], "signal_notes": WR.SIGNAL_NOTES}

    v = df[pd.to_numeric(df["winner_score"], errors="coerce") >= int(min_score)].copy()
    if hide_climax and "climax_warn" in v.columns:
        v = v[~v["climax_warn"].astype(str).str.lower().isin(["true", "1"])]
    if archetype:
        al = str(archetype).strip().lower().replace(" ", "_")
        v = v[v["predicted_archetype"].astype(str).str.lower().str.contains(al, regex=False)]
    sig_map = {
        "vol_comp": "vol_comp", "tight_coil": "vol_comp",
        "dormant_leader": "dormant_leader", "sleeping_sector": "dormant_leader",
        "ignition_thrust": "ignition_thrust", "delivery_jump": "ignition_thrust",
        "rs_126h": "rs_126h", "qtr_ei": "qtr_ei_48d", "opm_trough": "opm_trough",
        "cwip": "cwip_inflect", "bank_native": "bank_native", "fii_dii": "fii_dii_accum",
    }
    if signal:
        col = sig_map.get(str(signal).strip().lower(), str(signal).strip().lower())
        if col in v.columns:
            v = v[v[col].astype(str).str.lower().isin(["true", "1"])]

    total_matching = int(len(v))
    v = v.head(max(1, min(40, int(limit or 20)))).copy()
    if not v.empty and "sub_industry" in v.columns:
        from utils import pattern_engine as PE
        v["exit_watch_rule"] = v["sub_industry"].map(
            lambda ind: f"{PE.exit_archetype_for_industry(str(ind or ''))['archetype']}: {PE.exit_archetype_for_industry(str(ind or ''))['rule']}"
        )
    keep_cols = [c for c in (
        "symbol", "name", "winner_score", "predicted_archetype", "badges", "signal_price",
        "sub_industry", "v3_state", "vol_comp_ratio", "deliv_pct", "vol_x", "rs63_pct",
        "pat_yoy", "sales_yoy", "fii_dii_chg_q", "exit_watch_rule",
    ) if c in v.columns]
    ls = WR.learning_summary(root=root)
    return _sanitize({
        "as_of": str(df["signal_date"].iloc[0]) if "signal_date" in df.columns else "",
        "total_scanned": int(len(df)),
        "matching_count": total_matching,
        "candidates": v[keep_cols].to_dict(orient="records"),
        "self_learning_summary": ls.to_dict(orient="records") if not ls.empty else [],
        "signal_notes": WR.SIGNAL_NOTES,
    })


# ===================================================================== TOOL 11
def get_stock_story(
    symbol: str,
    lookback_days: int = 110,
    asof: Optional[str] = None,
    *,
    root: str = ".",
) -> dict:
    """Build the full 3-6 Month Story-of-the-Tape & Action Playbook for any NSE stock (live or strictly
    blind `asof` replay): phase-by-phase market/sector/S&R/9Y-peer evolution, big institutional volume
    anchor bars (Bull Anchor / Fresh-Base Episodic Pivot / Climax Squat / Bear Shakeout), last 12-session
    Delivery & Coil tape, strict PIT quarterly earnings/flows, and exact ₹ action plan with invalidation rules."""
    from utils import stock_timeline as ST
    sym = _norm_sym(symbol)
    if not sym:
        return {"error": "Provide a valid NSE symbol (e.g. 'NRBBEARING')."}
    days = max(45, min(240, int(lookback_days or 110)))
    return _sanitize(ST.build_stock_timeline(sym, lookback_days=days, asof=asof, root=root))


def get_technical_cockpit(
    symbol: str,
    lookback_days: int = 120,
    asof: Optional[str] = None,
    capital: float = 1_000_000.0,
    risk_pct: float = 1.0,
    *,
    root: str = ".",
) -> dict:
    """Unified Single-Stock Technical Cockpit telemetry: Decision Card, Conflict Resolver, 4-Level Execution Ladder,
    Position Sizer, Regime-Adaptive RSI, ADX Lifecycle, Tight Coil, NSE Delivery Conviction, RS Lead,
    Unified Dual-Layer S/R, and Valuation v6.2."""
    from utils import technical_cockpit as TC
    ck = TC.build_cockpit(
        ticker=symbol, lookback_days=int(lookback_days), asof=asof,
        capital=float(capital), risk_pct=float(risk_pct), root=root,
    )
    if "error" in ck:
        return _sanitize(ck)
    out = {k: v for k, v in ck.items() if k not in ("df_ohlcv", "rsi_series", "forensics", "story")}
    fx = ck.get("forensics") or {}
    r_fx = fx.get("r") or {}
    out["forensics_summary"] = {
        "action": fx.get("action"),
        "state": r_fx.get("state"),
        "supply": r_fx.get("supply"),
        "retention": r_fx.get("retention"),
        "shakeout": r_fx.get("shakeout"),
        "signature": r_fx.get("signature"),
    }
    st_ = ck.get("story") or {}
    out["latest_regime"] = st_.get("latest_regime")
    out["exit_watch"] = ck.get("exit_watch") or st_.get("exit_watch")
    out["wrong_if"] = (st_.get("action_plan") or {}).get("wrong_if") or (st_.get("playbook") or {}).get("wrong_if", [])
    out["recent_big_bars"] = (st_.get("big_volume_bars") or st_.get("big_bars") or [])[-5:]
    return _sanitize(out)


# ===================================================================== OPENAI TOOL SCHEMA & DISPATCHER
OPENAI_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "screen_stocks",
            "description": (
                "Screen the full NSE dashboard universe using exact deterministic filters: Weinstein Stage (1-4), "
                "Earnings Inflection (PIT annual S10/P16/R12 + PAT>=Sales + Forensics), model book eligibility "
                "(G4C / TF / V3_LEAN), chart setups ('50dma_bounce', 'near_breakout', 'fresh_breakout', 'vcp_dryup', "
                "'breakout_or_50dma_bounce'), exact % distance to 50-DMA / 200-DMA / 52W high, V3-Cycle sector state "
                "('CLEAN', 'TOP5', 'START_v3', 'HARD_EXIT'), sub-industry, liquidity, RS, and growth floors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "stage": {"type": "integer", "enum": [1, 2, 3, 4], "description": "Weinstein stage (2 = uptrend above 200-DMA with 50>200)."},
                    "earnings_inflection": {"type": "boolean", "description": "Require passing strict +92d PIT Earnings Inflection + Forensics gate (Grade A+/A by default)."},
                    "include_unlagged_grade_b": {"type": "boolean", "description": "Optional: also admit unlagged Yahoo/master quarterly acceleration Grade B stocks when earnings_inflection=True (default False)."},
                    "min_ei_grade": {"type": "string", "enum": ["A+", "A", "B"], "description": "Minimum Earnings Inflection grade (A+/A = strict PIT +92d; B = includes unlagged Yahoo quarterly)."},
                    "book_eligible": {"type": "string", "enum": ["G4C", "TF", "V3_LEAN", "ANY"], "description": "Require passing frozen model book gate."},
                    "setup": {
                        "type": "string",
                        "enum": ["50dma_bounce", "near_breakout", "fresh_breakout", "vcp_dryup", "breakout_or_50dma_bounce"],
                        "description": "High-signal chart entry trigger.",
                    },
                    "dist_50dma_min": {"type": "number", "description": "Minimum % distance from 50-DMA (e.g. -2.5)."},
                    "dist_50dma_max": {"type": "number", "description": "Maximum % distance from 50-DMA (e.g. 4.0 for bouncing near 50-DMA)."},
                    "dist_200dma_min": {"type": "number", "description": "Minimum % distance above 200-DMA."},
                    "dist_200dma_max": {"type": "number", "description": "Maximum % distance from 200-DMA."},
                    "max_dist_52wh_pct": {"type": "number", "description": "Maximum % below 52-week high (e.g. 8.0 means within 8% of 52W high)."},
                    "sector_state": {"type": "string", "enum": ["CLEAN", "TOP5", "START_v3", "HARD_EXIT"], "description": "V3-Cycle sub-industry state filter."},
                    "industry": {"type": "string", "description": "Sub-industry name substring (e.g. 'Pharma', 'Auto', 'Capital Markets')."},
                    "min_turn_cr": {"type": "number", "description": "Minimum 20d median daily turnover in Rs Crores (default 5.0)."},
                    "min_rs_3m": {"type": "number", "description": "Minimum 3-month relative strength vs Nifty."},
                    "min_sales_yoy": {"type": "number", "description": "Minimum Sales YoY %."},
                    "min_pat_yoy": {"type": "number", "description": "Minimum PAT YoY %."},
                    "min_roce": {"type": "number", "description": "Minimum ROCE %."},
                    "min_stock_score": {"type": "integer", "description": "Minimum 9Y-backtested /100 Stock Score (0-100)."},
                    "hide_veto": {"type": "boolean", "description": "Hide stocks capped by Hard-Veto safety guardrails (<=49 or <=64)."},
                    "sort_by": {"type": "string", "enum": ["composite", "stock_score", "dist_50dma", "dist_52wh", "rs_3m", "pat_yoy", "overall", "turn_cr", "v3_lean_rank"]},
                    "limit": {"type": "integer", "description": "Max rows to return (1-40, default 15)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_dossier",
            "description": "Get complete cross-engine telemetry for one NSE stock (technicals/MAs/stage/SIMBA, PIT fundamentals, valuation, V3-Cycle sector, model book ranks, recent breakouts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "NSE trading symbol, e.g. LAURUSLABS, MCX, ACUTAAS, MANORAMA."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_market_regime",
            "description": "Get unified live macro regime: Dual-MaxAlpha breadth (b200 & V3-Lean/TF split), G4c V3-Cycle Continuous Throttle & rot_6m, V3-Lean India VIX, Market Mood, Top-5 & HARD_EXIT sectors.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_books",
            "description": "Inspect live NAV, holdings, action queues, and top-15 candidates for frozen model portfolios (g4c, tf_max_alpha, v3_lean, v3_cycle, optcomp_v22, or all).",
            "parameters": {
                "type": "object",
                "properties": {
                    "book": {"type": "string", "enum": ["all", "g4c", "tf_max_alpha", "v3_lean", "v3_cycle", "optcomp_v22", "wfv3_nextgen", "simba_v2", "simba_v1", "simba"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sub_industry_cycle",
            "description": "Inspect V3_A Clean56 sub-industry cycle states (CLEAN_STAGE2, START_v3, SOFT_TRIM_50%, HARD_EXIT), breadth, RS, EW4 rank, and top stocks in a chosen industry.",
            "parameters": {
                "type": "object",
                "properties": {
                    "industry": {"type": "string", "description": "Optional sub-industry filter substring."},
                    "state": {"type": "string", "enum": ["CLEAN", "CLEAN_STAGE2", "START_v3", "SOFT_TRIM_50%", "HARD_EXIT"]},
                    "top_n": {"type": "integer", "description": "Max sectors to return (default 20)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scans_and_breakouts",
            "description": "Fetch latest Breakout Log hits (52W high / ATH / Squeeze), Consensus Agreement hits, Earnings Inflection leaders, SIMBA v1/v2 VCP/Dryup setups, 50-DMA Base Huggers, Smooth-Leader Core, Back-to-Back Institutional Volume bursts, and Multibagger screen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_type": {"type": "string", "enum": ["all", "breakouts", "consensus", "earnings_inflection", "simba", "simba_v2", "dma50_huggers", "smooth_core", "b2b_volume", "multibagger"]},
                    "max_sessions_ago": {"type": "integer", "description": "Max trading sessions since breakout (default 10)."},
                    "limit": {"type": "integer", "description": "Max rows per scan (default 15)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_portfolio",
            "description": "Audit a list of stock symbols (e.g. user holdings from Kite/Dhan) against Stage-2, 50/200-DMA, Earnings Inflection, V3-Cycle sector state (HARD_EXIT warnings), and G4c eligibility.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of NSE stock symbols to audit.",
                    },
                },
                "required": ["symbols"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_journal_insights",
            "description": "Summarize live trade journal performance from alert-state:trade_journal.json, splitting LEGACY vs LIVE cohorts, enforcing N<100 ANECDOTAL guard, 15-code reason attribution, override audit, and add discipline.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_pattern_analogs",
            "description": "Run deterministic Pattern Lab on any NSE stock (including outside Nifty-1000 like SAREGAMA, MANORAMA, TDPOWERSYS): active statistical situations, This Stock's Own Past matches, Peer Stocks in the Same Setup (cross-sectional twins), PIT earnings, FII+DII & Delivery flows, V3-Cycle sector state, and Sector-Adaptive Discretionary Exit Watch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "NSE symbol (e.g. SAREGAMA, MANORAMA, TDPOWERSYS)."},
                    "k": {"type": "integer", "description": "Number of own-stock past matches (default 8)."},
                    "since": {"type": "string", "description": "Optional YYYY-MM-DD floor for own-stock matches after a business re-rating (e.g. 2021-01-01)."},
                    "asof": {"type": "string", "description": "Optional YYYY-MM-DD point-in-time replay date."},
                    "include_peers": {"type": "boolean", "description": "Include peer stocks in the same chart setup (default True)."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_winner_radar",
            "description": "Query the self-learning Winner Archetype Radar funnel: Tight Spring Coil (VolComp), First Leader in Sleeping Sector (Dormant_Leader), Big Delivery Jump (Ignition_Thrust), 6M RS High, Qtr Earnings Jump (+48d PIT), OPM/CWIP Jump, Bank Native, FII+DII buying, plus live self-learning win-rate stats.",
            "parameters": {
                "type": "object",
                "properties": {
                    "min_score": {"type": "integer", "description": "Minimum Winner Pattern Score 0-5 (default 2)."},
                    "archetype": {"type": "string", "description": "Optional filter: Sleeping_Sector_Leader, Fast_Cyclical_Wave, Structural_Compounder."},
                    "signal": {"type": "string", "description": "Optional filter: vol_comp, dormant_leader, ignition_thrust, rs_126h, qtr_ei, opm_trough, cwip, bank_native, fii_dii."},
                    "hide_climax": {"type": "boolean", "description": "Hide stocks with Parabolic Climax / Squat warnings (default True)."},
                    "limit": {"type": "integer", "description": "Max candidates (default 20)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_story",
            "description": (
                "Run the full 3-6 Month Story-of-the-Tape & Action Playbook on ANY NSE stock (live or strictly blind "
                "`asof` replay): phase-by-phase Market/V3-Cycle/S&R/9Y-Peer evolution, Big Institutional Volume Anchor "
                "Bars (Bull Anchor, Fresh-Base Episodic Pivot Surge, Climax Squat, Bear Flush), last 12-session Delivery % "
                "& Coil tape, strict PIT quarterly earnings & FII+DII flows, and a deterministic ₹ Action Plan + 3 'I'm Wrong If...' rules."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "NSE symbol (e.g. NRBBEARING, UJJIVANSFB, MANORAMA)."},
                    "lookback_days": {"type": "integer", "description": "Calendar lookback window (default 110 days ≈ 3.5-4 months; 45-240)."},
                    "asof": {"type": "string", "description": "Optional YYYY-MM-DD strict zero-lookahead blind replay cutoff date."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_technical_cockpit",
            "description": (
                "Run the Unified Single-Stock Technical Cockpit on any NSE stock: Reconciled Verdict Card + Conflict Resolver, "
                "4-Level Execution Ladder (Trigger, Pullback Zone, Respect-Calibrated Swing Stop, Disaster GTT & Core Exit Watch), "
                "Inline Position Sizer, Regime-Adaptive RSI(14), ADX Trend Lifecycle, Tight Spring Coil, NSE Delivery Conviction, "
                "RS Leading Price, Unified Dual-Layer S/R, and Valuation v6.2 summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "NSE symbol (e.g. NRBBEARING, THELEELA, HEROMOTOCO)."},
                    "lookback_days": {"type": "integer", "description": "Lookback days for story & bars (default 120)."},
                    "asof": {"type": "string", "description": "Optional YYYY-MM-DD blind replay cutoff date."},
                    "capital": {"type": "number", "description": "Account capital in ₹ for position sizing (default 1000000)."},
                    "risk_pct": {"type": "number", "description": "Risk per trade % (default 1.0)."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_multibagger_screen",
            "description": (
                "Query the cached Multibagger screen (Steady Climber, Hidden Margin, Watch patterns including Cash & WC snap) "
                "and 'What must be true' 5Y EPS CAGR expectations, or check a specific list of portfolio symbols."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "enum": ["all", "steady", "hidden", "near", "watch", "cash_snap", "recovering", "held_jump", "quiet_leader", "two_big_days", "any"],
                        "description": "Pattern filter (default 'all' = Steady Climber or Hidden Margin; when symbols are passed, 'all' returns every requested symbol).",
                    },
                    "symbols": {"type": "array", "items": {"type": "string"}, "description": "Optional list of NSE symbols to score (e.g. portfolio holdings)."},
                    "above_200dma": {"type": "boolean", "description": "Optional filter to keep only stocks above 200-DMA (default false)."},
                    "min_turn_cr": {"type": "number", "description": "Min 63d median daily turnover in ₹ Cr (default 2.0)."},
                    "max_mcap_cr": {"type": "number", "description": "Optional max market cap in ₹ Cr."},
                    "industry": {"type": "string", "description": "Optional industry substring filter."},
                    "limit": {"type": "integer", "description": "Max rows returned (default 25, max 100)."},
                },
            },
        },
    },
]

_DISPATCH_MAP = {
    "screen_stocks": screen_stocks,
    "get_stock_dossier": get_stock_dossier,
    "get_market_regime": get_market_regime,
    "get_model_books": get_model_books,
    "get_sub_industry_cycle": get_sub_industry_cycle,
    "get_scans_and_breakouts": get_scans_and_breakouts,
    "audit_portfolio": audit_portfolio,
    "get_journal_insights": get_journal_insights,
    "get_pattern_analogs": get_pattern_analogs,
    "get_winner_radar": get_winner_radar,
    "get_stock_story": get_stock_story,
    "get_technical_cockpit": get_technical_cockpit,
    "get_multibagger_screen": get_multibagger_screen,
}


def dispatch_tool(name: str, arguments: Optional[Dict[str, Any]] = None, *, root: str = ".") -> dict:
    """Execute a registered read-only dashboard tool by name with strict argument filtering."""
    fn = _DISPATCH_MAP.get(str(name or "").strip())
    if fn is None:
        return {"error": f"Unknown tool '{name}'. Available: {sorted(_DISPATCH_MAP.keys())}"}
    args = dict(arguments or {})
    import inspect
    valid_params = set(inspect.signature(fn).parameters.keys()) - {"root"}
    filtered = {k: v for k, v in args.items() if k in valid_params and v is not None}
    try:
        return fn(**filtered, root=root)
    except Exception as exc:
        return {"error": f"Tool '{name}' failed: {type(exc).__name__}: {exc}"}
