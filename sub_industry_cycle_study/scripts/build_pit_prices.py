"""Step 1 (Option B Phase 0): Build strictly PIT Prices, Corporate Actions (PR + TR), & Entity-Stitched Parquet.

Outputs under C:\\Users\\adity\\.gemini\\antigravity\\brain\\40c6abb7-9cd2-4dc5-b585-90209394eacd\\scratch\\sub_industry_pit_store\\:
  - pit_prices_2016_2026.parquet
  - ca_audit_ledger.parquet
"""
from __future__ import annotations

import glob
import os
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

NSE11_ROOT = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\multi_regime_10y\nse_11y"
REPO_ROOT = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\repo_live"
BACKFILL7_ROOT = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\nse_backfill_7y"
OUT_DIR = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\sub_industry_pit_store"

os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, REPO_ROOT)

NON_OP_RE = re.compile(
    r"(-RE\d*$|-PP$|BEES$|ETF$|IETF$|^SETF|^NETF|LIQUID|LIQID|GILT|GOLD|SILVER|NIFTY|SENSEX|SDL|BOND|DEBT|OVERNIGHT|MID150|SML250|ALPHA|LOWVOL|MOM100|MON100|MAFANG|HNGSN|BHARAT22|CPSE|^GROWEV$|^ICICILIQ$|^SETFNIF50$|^NETFIT$)",
    re.I,
)
DIV_AMT_RE = re.compile(r"(?:Rs\.?|Re\.?|INR)\s*[:/\-]?\s*(\d+(?:\.\d+)?)", re.I)
BONUS_RATIO_RE = re.compile(r"Bonus\s+(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", re.I)


def load_raw_bhavcopies() -> pd.DataFrame:
    files: List[str] = []
    for f in sorted(glob.glob(os.path.join(NSE11_ROOT, "data/nse/prices/*.parquet"))):
        bn = os.path.basename(f)
        if "2016_01.parquet" <= bn <= "2026_10.parquet":
            files.append(f)
    for f in sorted(glob.glob(os.path.join(REPO_ROOT, "data/nse/prices/*.parquet"))):
        if os.path.basename(f) >= "2026_11.parquet":
            files.append(f)
    files += sorted(glob.glob(os.path.join(REPO_ROOT, "data/nse/prices/d/*.parquet")))

    parts = [pd.read_parquet(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["raw_symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["series"] = df["series"].astype(str).str.strip().str.upper()
    df = df[df["series"].isin(["EQ", "BE", "BZ"])].copy()

    # Deduplicate same [raw_symbol, date] prioritizing EQ > BE > BZ
    df["_sr"] = df["series"].map({"EQ": 0, "BE": 1, "BZ": 2}).fillna(9)
    df = (
        df.sort_values(["raw_symbol", "date", "_sr"])
        .drop_duplicates(["raw_symbol", "date"], keep="first")
        .drop(columns=["_sr", "symbol"])
    )
    df["is_eq"] = df["series"] == "EQ"
    df["is_t2t"] = df["series"].isin(["BE", "BZ"])
    df["is_operating_equity"] = ~df["raw_symbol"].str.contains(NON_OP_RE, regex=True, na=False)
    return df


def build_symbol_chain_map() -> Dict[str, str]:
    """Build canonical entity_id chain (old -> ... -> latest new) from symbol_changes.csv."""
    sc_path = os.path.join(REPO_ROOT, "data/nse/symbol_changes.csv")
    if not os.path.exists(sc_path):
        return {}
    sc = pd.read_csv(sc_path)
    sc["old"] = sc["old"].astype(str).str.strip().str.upper()
    sc["new"] = sc["new"].astype(str).str.strip().str.upper()
    sc["date"] = pd.to_datetime(sc["date"], errors="coerce")
    sc = sc.dropna(subset=["old", "new"]).sort_values("date")

    direct: Dict[str, str] = {}
    for r in sc.itertuples():
        if r.old and r.new and r.old != r.new:
            direct[r.old] = r.new

    canon: Dict[str, str] = {}
    for k in direct:
        cur = k
        seen = {cur}
        while cur in direct and direct[cur] not in seen:
            cur = direct[cur]
            seen.add(cur)
        canon[k] = cur
    return canon


def _parse_dividend_rs(subject: Any) -> float:
    if subject is None or pd.isna(subject):
        return 0.0
    s = str(subject)
    # Sum all Rs X per share amounts mentioned (handles combined Interim + Special Dividend subjects)
    matches = DIV_AMT_RE.findall(s)
    if not matches:
        return 0.0
    vals = [float(x) for x in matches]
    return float(sum(vals))


def _load_merged_corp_actions(canon_map: Dict[str, str]) -> pd.DataFrame:
    p1 = os.path.join(NSE11_ROOT, "data/nse/corp_actions.csv")
    p2 = os.path.join(REPO_ROOT, "data/nse/corp_actions.csv")
    ca = pd.concat([pd.read_csv(p) for p in (p1, p2) if os.path.exists(p)], ignore_index=True)
    ca["raw_symbol"] = ca["symbol"].astype(str).str.strip().str.upper()
    ca["entity_id"] = ca["raw_symbol"].map(lambda s: canon_map.get(s, s))
    ca["ex_date"] = pd.to_datetime(ca["ex_date"], errors="coerce").dt.normalize()
    ca["kind"] = ca["kind"].astype(str).str.strip().str.lower()
    ca["factor"] = pd.to_numeric(ca["factor"], errors="coerce")
    ca = ca.dropna(subset=["ex_date"]).drop_duplicates(["entity_id", "ex_date", "kind", "subject"], keep="last")

    # Merge verified demergers from nse_backfill_7y
    dem_path = os.path.join(BACKFILL7_ROOT, "demerger_factors_verified.csv")
    verified_dem: Dict[Tuple[str, pd.Timestamp], float] = {}
    if os.path.exists(dem_path):
        dm = pd.read_csv(dem_path)
        scol = "symbol" if "symbol" in dm.columns else dm.columns[0]
        dcol = next((c for c in dm.columns if "date" in c.lower()), dm.columns[1])
        fcol = next((c for c in dm.columns if "factor" in c.lower() or "ratio" in c.lower()), None)
        if fcol:
            for r in dm.itertuples():
                sym = str(getattr(r, scol)).strip().upper()
                ent = canon_map.get(sym, sym)
                dt = pd.to_datetime(getattr(r, dcol), errors="coerce")
                fv = pd.to_numeric(getattr(r, fcol), errors="coerce")
                if pd.notna(dt) and pd.notna(fv) and 0.05 < float(fv) < 1.0:
                    verified_dem[(ent, dt.normalize())] = float(fv)

    # Assign verified demerger factors to matching CA rows
    dem_mask = ca["kind"] == "demerger"
    for idx in ca[dem_mask].index:
        ent = ca.at[idx, "entity_id"]
        ex = ca.at[idx, "ex_date"]
        for off in (0, -1, 1, -2, 2):
            hit = verified_dem.get((ent, ex + pd.Timedelta(days=off)))
            if hit is not None:
                ca.at[idx, "factor"] = hit
                break

    # Fix combined "Bonus a:b / Face Value Split ..." rows where CSV only recorded the split factor
    extra_bonuses = []
    for r in ca.itertuples():
        subj = str(r.subject or "")
        if r.kind == "split" and "bonus" in subj.lower():
            m = BONUS_RATIO_RE.search(subj)
            if m:
                a, b = float(m.group(1)), float(m.group(2))
                if a > 0 and b > 0:
                    bfac = b / (a + b)
                    extra_bonuses.append({
                        "symbol": r.symbol, "ex_date": r.ex_date, "record_date": r.record_date,
                        "subject": f"Bonus {m.group(1)}:{m.group(2)} (extracted from combined split+bonus)",
                        "kind": "bonus", "factor": bfac, "face_val": r.face_val,
                        "raw_symbol": r.raw_symbol, "entity_id": r.entity_id,
                    })
    if extra_bonuses:
        ca = pd.concat([ca, pd.DataFrame(extra_bonuses)], ignore_index=True)
    return ca


def main() -> None:
    print("[1/5] Loading raw unadjusted NSE CM bhavcopies (2016-2026)...")
    df = load_raw_bhavcopies()
    canon_map = build_symbol_chain_map()
    df["entity_id"] = df["raw_symbol"].map(lambda s: canon_map.get(s, s))

    # Check and resolve any date collisions caused by entity_id stitching (keep latest/EQ)
    n_before = len(df)
    df["_sr"] = df["series"].map({"EQ": 0, "BE": 1, "BZ": 2}).fillna(9)
    df["_is_canon"] = (df["raw_symbol"] == df["entity_id"]).astype(int)
    df = (
        df.sort_values(["entity_id", "date", "_is_canon", "_sr"], ascending=[True, True, False, True])
        .drop_duplicates(["entity_id", "date"], keep="first")
        .drop(columns=["_sr", "_is_canon"])
        .sort_values(["entity_id", "date"])
        .reset_index(drop=True)
    )
    print(f"  Rows: {n_before:,} -> {len(df):,} after entity_id collision check ({n_before - len(df)} overlapped rows resolved) | Entities: {df['entity_id'].nunique():,}")

    print("[2/5] Building Corporate Action + Dividend + Demerger ledger...")
    ca = _load_merged_corp_actions(canon_map)
    from utils import nse_prices as npx

    # Build acts dict per entity_id for _factors_split_aware (splits/bonus/consolidations/rights)
    acts_pr: Dict[str, List[tuple]] = {}
    ca_records: List[Dict[str, Any]] = []

    for r in ca.itertuples():
        if r.kind in ("split", "bonus", "consolidation") and pd.notna(r.factor) and 0 < float(r.factor) < 20.0:
            acts_pr.setdefault(r.entity_id, []).append((r.ex_date, float(r.factor), r.kind, None))
            ca_records.append({
                "entity_id": r.entity_id, "raw_symbol": r.raw_symbol, "ex_date": r.ex_date,
                "kind": r.kind, "factor": float(r.factor), "div_rs": 0.0,
                "source": "nse_corp_actions", "subject": str(r.subject),
            })
        elif r.kind == "demerger" and pd.notna(r.factor) and 0.05 < float(r.factor) < 1.0:
            acts_pr.setdefault(r.entity_id, []).append((r.ex_date, float(r.factor), "demerger", None))
            ca_records.append({
                "entity_id": r.entity_id, "raw_symbol": r.raw_symbol, "ex_date": r.ex_date,
                "kind": "demerger", "factor": float(r.factor), "div_rs": 0.0,
                "source": "verified_demerger", "subject": str(r.subject),
            })

    # Parse dividend amounts keyed by (entity_id, ex_date)
    div_rows = ca[ca["kind"] == "dividend"].copy()
    div_rows["div_rs"] = div_rows["subject"].map(_parse_dividend_rs)
    div_agg = div_rows[div_rows["div_rs"] > 0].groupby(["entity_id", "ex_date"], as_index=False)["div_rs"].sum()
    div_map: Dict[str, Dict[pd.Timestamp, float]] = {}
    for r in div_agg.itertuples():
        div_map.setdefault(r.entity_id, {})[r.ex_date] = float(r.div_rs)

    # Pending unverified demergers & rights
    unv_dem_map: Dict[str, List[Tuple[pd.Timestamp, str]]] = {}
    for r in ca[(ca["kind"] == "demerger") & (ca["factor"].isna())].itertuples():
        unv_dem_map.setdefault(r.entity_id, []).append((r.ex_date, str(r.subject)))

    rights_map: Dict[str, List[Tuple[pd.Timestamp, tuple, str]]] = {}
    for r in ca[ca["kind"] == "rights"].itertuples():
        parsed = npx._parse_rights(str(r.subject)) if hasattr(npx, "_parse_rights") else None
        if parsed:
            rights_map.setdefault(r.entity_id, []).append((r.ex_date, parsed, str(r.subject)))

    print("[3/5] Computing from-scratch Price-Return and Total-Return factors + CA jump patching...")
    # Pre-allocate output arrays aligned to df
    n = len(df)
    adj_pr_close = np.full(n, np.nan, dtype=np.float64)
    adj_tr_close = np.full(n, np.nan, dtype=np.float64)
    ret_pr = np.full(n, np.nan, dtype=np.float64)
    ret_tr = np.full(n, np.nan, dtype=np.float64)
    pr_factor_arr = np.ones(n, dtype=np.float64)
    tr_factor_arr = np.ones(n, dtype=np.float64)
    div_rs_arr = np.zeros(n, dtype=np.float64)
    turn_cr_arr = (df["close"].values.astype(float) * df["volume"].values.astype(float)) / 1e7
    med_turn_20 = np.full(n, np.nan, dtype=np.float64)
    inferred_uc = np.zeros(n, dtype=np.int8)
    inferred_lc = np.zeros(n, dtype=np.int8)

    # Group boundaries cleanly via sort + groupby indices
    for ent, idx in df.groupby("entity_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        g = df.iloc[pos]
        m = len(g)
        o = g["open"].values.astype(float)
        h = g["high"].values.astype(float)
        l = g["low"].values.astype(float)
        c = g["close"].values.astype(float)
        pc = g["prev_close"].values.astype(float)
        dts = pd.DatetimeIndex(g["date"].values)
        is_op = bool(g["is_operating_equity"].iloc[-1])

        # Circuit heuristics
        flat = (h <= l * 1.0005) | ((h - l) / np.maximum(c, 1e-6) < 0.002)
        rr = np.where(pc > 0, c / pc - 1.0, 0.0)
        inferred_uc[pos] = (flat & (rr >= 0.045)).astype(np.int8)
        inferred_lc[pos] = (flat & (rr <= -0.045)).astype(np.int8)

        # Rolling 20-session median turnover (strictly trailing [t-19..t])
        t_ser = pd.Series(turn_cr_arr[pos])
        med_turn_20[pos] = t_ser.rolling(20, min_periods=5).median().values

        if m == 1:
            adj_pr_close[pos] = c
            adj_tr_close[pos] = c
            continue

        # Base price-return factors from explicit CA ledger (split/bonus/consolidation/verified demerger)
        f_px, _ = npx._factors_split_aware(g, acts_pr.get(ent, []))

        # Map unverified demergers by open[ex] / close[ex-1]
        dt_vals = dts.values
        for ex_dt, subj in unv_dem_map.get(ent, []):
            k = int(np.searchsorted(dt_vals, np.datetime64(ex_dt)))
            if 0 < k < m and (dts[k] - ex_dt).days <= 6 and c[k - 1] > 0 and o[k] > 0:
                if abs(f_px[k] - 1.0) < 1e-6:
                    # Only infer demerger drop if consecutive sessions moved <= -10%
                    dem_f = float(o[k] / c[k - 1])
                    if 0.15 <= dem_f <= 0.96 and c[k] / c[k - 1] <= 0.96:
                        f_px[k] = dem_f
                        ca_records.append({
                            "entity_id": ent, "raw_symbol": ent, "ex_date": dts[k],
                            "kind": "demerger", "factor": round(dem_f, 5), "div_rs": 0.0,
                            "source": "inferred_demerger_open", "subject": subj,
                        })

        # Map rights issues TERP adjustment
        for ex_dt, r_info, subj in rights_map.get(ent, []):
            k = int(np.searchsorted(dt_vals, np.datetime64(ex_dt)))
            if 0 < k < m and (dts[k] - ex_dt).days <= 6 and c[k - 1] > 0:
                new_s, held_s, issue_px = r_info
                terp = (held_s * c[k - 1] + new_s * issue_px) / (held_s + new_s)
                rfac = float(terp / c[k - 1])
                if 0.25 <= rfac <= 0.995 and abs(f_px[k] - 1.0) < 1e-6:
                    f_px[k] = rfac
                    ca_records.append({
                        "entity_id": ent, "raw_symbol": ent, "ex_date": dts[k],
                        "kind": "rights", "factor": round(rfac, 5), "div_rs": 0.0,
                        "source": "nse_rights_terp", "subject": subj,
                    })

        # Patch any remaining unmatched consecutive-day NSE prev_close CA jumps on operating equities
        if is_op:
            gap_d = np.r_[999, (dts[1:] - dts[:-1]).days.values]
            for k in range(1, m):
                if abs(f_px[k] - 1.0) > 1e-4:
                    continue
                if gap_d[k] <= 7 and c[k - 1] > 0 and pc[k] > 0:
                    lag_r = c[k] / c[k - 1] - 1.0
                    raw_r = c[k] / pc[k] - 1.0
                    if abs(lag_r) > 0.35 and abs(raw_r) < 0.22:
                        nse_fac = float(pc[k] / c[k - 1])
                        if 0.04 <= nse_fac <= 20.0 and abs(nse_fac - 1.0) > 0.20:
                            f_px[k] = nse_fac
                            ca_records.append({
                                "entity_id": ent, "raw_symbol": str(g["raw_symbol"].iloc[k]), "ex_date": dts[k],
                                "kind": "unlogged_ca", "factor": round(nse_fac, 5), "div_rs": 0.0,
                                "source": "nse_prev_close_ca_patch", "subject": f"NSE prev_close={pc[k]} vs lag_close={c[k-1]}",
                            })

        # Build Total-Return factor by adding parsed cash dividends at ex_date
        f_tr = f_px.copy()
        ent_divs = div_map.get(ent, {})
        for ex_dt, d_rs in ent_divs.items():
            k = int(np.searchsorted(dt_vals, np.datetime64(ex_dt)))
            if 0 < k < m and (dts[k] - ex_dt).days <= 5 and c[k - 1] > 0:
                # Account for any split/bonus occurring BEFORE/ON ex-date? `d_rs` is declared per old/new share;
                # compare against pc[k] if pre_close differs cleanly
                base_px = pc[k] if (pc[k] > 0 and abs(pc[k] - c[k - 1]) / max(c[k - 1], 1e-6) < 0.10) else c[k - 1]
                # If raw dividend < 35% of base price (guards rare percentage-face-value strings like "200%"), apply TR factor
                if 0.0 < d_rs < 0.35 * base_px:
                    div_fac = max(0.50, (base_px - d_rs) / base_px)
                    f_tr[k] *= div_fac
                    div_rs_arr[pos[k]] += d_rs
                    ca_records.append({
                        "entity_id": ent, "raw_symbol": str(g["raw_symbol"].iloc[k]), "ex_date": dts[k],
                        "kind": "dividend", "factor": round(div_fac, 6), "div_rs": round(d_rs, 2),
                        "source": "parsed_dividend_rs", "subject": f"Div Rs {d_rs:.2f} / pre {base_px:.2f}",
                    })

        # Backward cumulative adjustment factors: scale[t] = prod_{j > t} factor[j]
        cum_pr = np.cumprod(f_px[::-1])[::-1]
        sc_pr = np.r_[cum_pr[1:], 1.0]
        cum_tr = np.cumprod(f_tr[::-1])[::-1]
        sc_tr = np.r_[cum_tr[1:], 1.0]

        ap = c * sc_pr
        at = c * sc_tr
        rp = np.full(m, np.nan, dtype=np.float64)
        rt = np.full(m, np.nan, dtype=np.float64)
        rp[1:] = np.where((ap[:-1] > 0) & np.isfinite(ap[:-1]), ap[1:] / ap[:-1] - 1.0, np.nan)
        rt[1:] = np.where((at[:-1] > 0) & np.isfinite(at[:-1]), at[1:] / at[:-1] - 1.0, np.nan)

        adj_pr_close[pos] = ap
        adj_tr_close[pos] = at
        ret_pr[pos] = rp
        ret_tr[pos] = rt
        pr_factor_arr[pos] = f_px
        tr_factor_arr[pos] = f_tr

    df["adj_pr_close"] = adj_pr_close
    df["adj_tr_close"] = adj_tr_close
    df["ret_pr"] = ret_pr
    df["ret_tr"] = ret_tr
    df["pr_factor"] = pr_factor_arr
    df["tr_factor"] = tr_factor_arr
    df["div_rs"] = div_rs_arr
    df["turn_cr"] = turn_cr_arr
    df["med_turn_20d_cr"] = med_turn_20
    df["inferred_uc"] = inferred_uc
    df["inferred_lc"] = inferred_lc

    print("[4/5] Writing pit_prices_2016_2026.parquet & ca_audit_ledger.parquet...")
    px_out = os.path.join(OUT_DIR, "pit_prices_2016_2026.parquet")
    ca_out = os.path.join(OUT_DIR, "ca_audit_ledger.parquet")
    df.to_parquet(px_out, index=False)
    ca_led = pd.DataFrame(ca_records).sort_values(["ex_date", "entity_id"]).reset_index(drop=True)
    ca_led.to_parquet(ca_out, index=False)
    print(f"[5/5] Done! {px_out}: {len(df):,} rows ({os.path.getsize(px_out)/1e6:.1f} MB)")
    print(f"             {ca_out}: {len(ca_led):,} rows | by source: {ca_led['source'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
