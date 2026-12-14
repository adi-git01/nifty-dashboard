"""
🎯 Winner Archetype Radar — Early Multi-Bagger Signal Engine & Self-Learning Ledger.

Implements the orthogonal alpha signals discovered in our 10-year NSE Winner Capture study:
  1. Tight Spring Coil (`vol_comp`): daily swings shrink quietly near highs (20d/63d range ≤ 0.85,
     within 15% of 52W high, > 100-DMA). Spots squeezes ~2 months before VCP with lowest crash risk.
  2. First Leader in a Sleeping Sector (`dormant_leader`): top-2 3M RS leader breaking above 50-DMA
     while its sub-industry is still asleep (sector breadth < 45% or early START_v3).
  3. Big Delivery Jump (`ignition_thrust`): +4% 1d (or +6% 3d) jump on ≥2× volume AND elevated real
     NSE Delivery % (≥45% or ≥1.35× 20d median).
  4. 6-Month RS New High (`rs_126h`): stock/Nifty ratio hitting a 6-month high (often leading price).
  5. Fundamental Inflections (strictly PIT):
       - Quarterly Earnings Jump (+48d PIT): Sales YoY ≥15%, PAT YoY ≥20%, OPM expanding
       - OPM Trough Jump (+92d PIT): Annual OPM +2.0 pp YoY with positive PAT
       - CWIP Capex Inflection (+92d PIT): CWIP ≥ 20% of Fixed Assets with stable/rising ROCE
       - Bank / NBFC Native: Low/improving GNPA + PAT YoY ≥15% + ROE ≥12%
  6. Smart-Money & Risk Badges (info / caution):
       - FII + DII Accumulation (+0.25 pp QoQ)
       - Retail Crowd Warning (shareholders jumped ≥15% QoQ)
       - Parabolic Climax / Squat Warning (≥50% over 200-DMA + squat or ≥25% over 50-DMA)

Self-Learning Loop:
  - Every EOD (`run_daily_signals.py`), `update_log()` scans liquid NSE stocks, writes today's
    snapshot (`data/winner_radar_latest.csv`), and appends new triggers with ALL parameters to
    `data/winner_archetype_log.csv` (15-session per-ticker cooldown).
  - `utils/signal_scorecard.py` (`Signal Lab`) automatically grades `winner_archetype_log.csv`
    (overall + per archetype + Score ≥ 3) at 5 / 21 / 63 / 126 sessions vs market median!
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import pattern_engine as PE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RADAR_LATEST = "data/winner_radar_latest.csv"
RADAR_LOG = "data/winner_archetype_log.csv"

MIN_TURN_CR = 2.0
MIN_PRICE = 20.0
LOG_COOLDOWN_DAYS = 21  # calendar days (~15 sessions)

SIGNAL_NOTES = {
    "Tight Spring Coil (VolComp)": (
        "Daily price swings quietly shrink (20-day range ≤ 85% of 63-day range) while the stock holds "
        "within 15% of its 52-week high above the 100-DMA. Spots institutional coiling ~2 months before VCP."
    ),
    "First Leader in Sleeping Sector (Dormant_Leader)": (
        "The #1 or #2 strongest stock (3-month RS > 0, above 50-DMA) inside an industry where most peers "
        "are still asleep (sector breadth < 45%). Catches Chemicals, Metals, Defence, and Oil waves weeks early."
    ),
    "Big Delivery Jump (Ignition_Thrust)": (
        "A sharp up-move (+4% in 1 day or +6% in 3 days) backed by ≥2× normal volume AND real NSE delivery buying "
        "(≥45% delivery or ≥1.35× its 20-day norm) — separates real institutional buying from intraday spikes."
    ),
    "6M RS New High (RS_126H)": (
        "The stock's strength line vs Nifty 50 hits a 6-month high — often breaks out BEFORE the price chart does."
    ),
    "Quarterly Earnings Jump (+48d PIT)": (
        "Latest quarterly results (with strict 48-day reporting lag) show Sales ≥+15% YoY, Profit ≥+20% YoY, "
        "and steady/expanding operating margins. #1 portfolio booster in our 3-year backtest (25.2% CAGR)."
    ),
    "OPM Trough / CWIP Capex Jump (+92d PIT)": (
        "Operating profit margins jumped ≥2 percentage points YoY OR big factory capex (CWIP ≥20% of fixed assets) "
        "is about to go live without hurting ROCE. #1 booster in our 10-year backtest (20.8% CAGR)."
    ),
    "Bank / NBFC Native Check": (
        "Built specifically for lenders (since OPM/CWIP don't apply to banks): low/improving Gross NPA (≤3.5%), "
        "Profit ≥+15% YoY, and ROE ≥12%."
    ),
    "FII + DII Buying (Flow Badge)": (
        "Foreign + Domestic institutional ownership increased by at least +0.25 percentage points last quarter. "
        "Used as a confirmation badge (not a hard veto, since FIIs sell indiscriminately during global selloffs)."
    ),
    "Retail Crowd Warning": (
        "Small shareholder count jumped ≥15% in a single quarter — classic warning of crowded retail chasing."
    ),
    "Parabolic Climax Warning": (
        "Stock is stretched ≥50% above its 200-DMA with high-volume churn/squat or ≥25% over 50-DMA. "
        "43% of these suffer a -15%+ drop within 3 months — never chase fresh buys here."
    ),
}

LOG_COLS = [
    "signal_date", "ticker", "name", "sub_industry", "predicted_archetype", "winner_score",
    "signal_price", "current_price", "return_since_signal", "ret_5d", "ret_21d", "ret_63d", "ret_126d",
    "vol_comp", "dormant_leader", "ignition_thrust", "rs_126h",
    "qtr_ei_48d", "opm_trough", "cwip_inflect", "bank_native",
    "fii_dii_accum", "retail_crowd_warn", "climax_warn",
    "vol_comp_ratio", "deliv_pct", "vol_x", "rs63_pct",
    "dist_50dma", "dist_100dma", "dist_200dma", "dist_52wh",
    "v3_state", "sector_b50", "pat_yoy", "sales_yoy", "fii_dii_chg_q",
    "exit_watch_rule", "badges", "status",
]

BANK_KEYWORDS = ("bank", "nbfc", "housing finance", "finance", "microfinance", "lending", "fintech")


def _is_bank_sector(ind: str) -> bool:
    s = str(ind or "").lower()
    return any(k in s for k in BANK_KEYWORDS)


def _load_surveillance_blocks(root: str) -> set[str]:
    out: set[str] = set()
    p = os.path.join(root, "data", "nse", "surveillance.csv")
    if not os.path.exists(p):
        return out
    try:
        df = pd.read_csv(p)
        sym_col = next((c for c in ("symbol", "SYMBOL", "ticker") if c in df.columns), None)
        if not sym_col:
            return out
        for _, r in df.iterrows():
            txt = " ".join(str(v) for v in r.values if pd.notna(v)).upper()
            if any(k in txt for k in ("GSM", "ESM", "STAGE IV", "STAGE 4", "T2T")):
                out.add(PE.bare_sym(r[sym_col]))
    except Exception:
        pass
    return out


def _load_name_map(root: str) -> Dict[str, str]:
    names: Dict[str, str] = {}
    mm_files = sorted(glob.glob(os.path.join(root, "data", "cache", "market_master_*.parquet")))
    if mm_files:
        try:
            mm = pd.read_parquet(mm_files[-1], columns=["ticker", "name"])
            for tk, nm in zip(mm["ticker"], mm["name"]):
                if pd.notna(tk) and pd.notna(nm):
                    names[PE.bare_sym(tk)] = str(nm)
        except Exception:
            pass
    p = os.path.join(root, "data", "nifty1000_list.csv")
    if os.path.exists(p):
        try:
            u = pd.read_csv(p)
            nc = next((c for c in ("Company Name", "Name", "name") if c in u.columns), None)
            if nc and "Ticker" in u.columns:
                for tk, nm in zip(u["Ticker"], u[nc]):
                    s = PE.bare_sym(tk)
                    if s and s not in names and pd.notna(nm):
                        names[s] = str(nm)
        except Exception:
            pass
    return names


def _load_cycle_pulse_map(root: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    p = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    if not os.path.exists(p):
        return out
    try:
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            ind = str(r.get("industry") or "").strip()
            if ind:
                out[ind.lower()] = {
                    "v3_state": str(r.get("v3_state") or "Unknown"),
                    "b50": float(r["b50"]) if pd.notna(r.get("b50")) else np.nan,
                    "b200": float(r["b200"]) if pd.notna(r.get("b200")) else np.nan,
                    "v3_rank": int(r["v3_rank"]) if pd.notna(r.get("v3_rank")) else None,
                }
    except Exception:
        pass
    return out


def _latest_pit_fundamentals_map(as_of: pd.Timestamp, root: str) -> Dict[str, Dict[str, Any]]:
    """Build fast O(N) lookup of latest PIT annual (+92d) + quarterly (+48d) signals per bare symbol.
    Uses the actual latest row per symbol (`drop_duplicates(..., keep='last')`) — NEVER `groupby().last()`,
    which backfilled stale 1-3Y old PAT YoY onto currently loss-making stocks!"""
    res: Dict[str, Dict[str, Any]] = {}
    ann = PE._load_annual_pit_table(root)
    if not ann.empty:
        a = ann[ann["avail_date"] <= as_of].sort_values(["sym", "period"]).drop_duplicates("sym", keep="last")
        for r in a.itertuples(index=False):
            cwip_ratio = (
                float(r.cwip) / float(r.fixed_assets)
                if pd.notna(getattr(r, "cwip", np.nan)) and pd.notna(getattr(r, "fixed_assets", np.nan)) and float(r.fixed_assets) > 5.0
                else np.nan
            )
            opm_trough = bool(pd.notna(r.d_opm) and r.d_opm >= 2.0 and pd.notna(r.np) and r.np > 0)
            cwip_inflect = bool(pd.notna(cwip_ratio) and cwip_ratio >= 0.20 and pd.notna(r.roce_eff) and r.roce_eff >= 10.0)
            res[r.sym] = {
                "ann_sales_yoy": float(r.sales_yoy) if pd.notna(r.sales_yoy) else np.nan,
                "ann_pat_yoy": float(r.pat_yoy) if pd.notna(r.pat_yoy) else np.nan,
                "ann_d_opm": float(r.d_opm) if pd.notna(r.d_opm) else np.nan,
                "roce": float(r.roce_eff) if pd.notna(r.roce_eff) else np.nan,
                "opm_trough": opm_trough,
                "cwip_inflect": cwip_inflect,
                "qtr_ei_48d": False,
                "bank_native": False,
                "fii_dii_accum": False,
                "retail_crowd_warn": False,
                "fii_dii_chg_q": np.nan,
                "pat_yoy": float(r.pat_yoy) if pd.notna(r.pat_yoy) else np.nan,
                "sales_yoy": float(r.sales_yoy) if pd.notna(r.sales_yoy) else np.nan,
            }

    qtr = PE._load_qtr_pit_table(root)
    if not qtr.empty:
        q_avail = qtr[qtr["avail_date"] <= as_of].sort_values(["sym", "period"])
        # Read latest financial quarter & latest shareholding filing separately (never backfill stale quarters!)
        q_fin = (q_avail[q_avail["has_fin"]] if "has_fin" in q_avail.columns else q_avail).drop_duplicates("sym", keep="last")
        q_shp = (q_avail[q_avail["has_shp"]] if "has_shp" in q_avail.columns else q_avail).drop_duplicates("sym", keep="last")

        for r in q_fin.itertuples(index=False):
            d = res.setdefault(r.sym, {
                "ann_sales_yoy": np.nan, "ann_pat_yoy": np.nan, "ann_d_opm": np.nan, "roce": np.nan,
                "opm_trough": False, "cwip_inflect": False, "qtr_ei_48d": False, "bank_native": False,
                "fii_dii_accum": False, "retail_crowd_warn": False, "fii_dii_chg_q": np.nan,
                "pat_yoy": np.nan, "sales_yoy": np.nan,
            })
            qs = float(r.q_sales_yoy) if pd.notna(r.q_sales_yoy) else np.nan
            qp = float(r.q_pat_yoy) if pd.notna(r.q_pat_yoy) else np.nan
            qopm = float(r.q_d_opm) if pd.notna(r.q_d_opm) else np.nan
            q_np = float(r.np) if pd.notna(getattr(r, "np", np.nan)) else np.nan
            if pd.notna(qs):
                d["sales_yoy"] = qs
            if pd.notna(qp):
                d["pat_yoy"] = qp
            elif pd.notna(q_np) and q_np <= 0:
                # Loss-making latest quarter must NOT inherit stale positive annual PAT YoY
                d["pat_yoy"] = np.nan
            d["qtr_ei_48d"] = bool(
                pd.notna(qs) and qs >= 15.0
                and pd.notna(qp) and qp >= 20.0
                and (pd.isna(q_np) or q_np > 0)
                and (pd.isna(qopm) or qopm >= -0.5)
            )
            gnpa = float(r.gnpa) if pd.notna(r.gnpa) else np.nan
            roce = d.get("roce", np.nan)
            # Require actual disclosed GNPA <= 3.5% (or verified ROCE >= 12% when GNPA undisclosed for non-lending financials)
            gnpa_ok = bool(np.isfinite(gnpa) and gnpa <= 3.5)
            roce_ok = bool(np.isfinite(roce) and roce >= 12.0)
            d["bank_native"] = bool(
                (gnpa_ok or (pd.isna(gnpa) and roce_ok))
                and pd.notna(d["pat_yoy"]) and d["pat_yoy"] >= 15.0
                and (pd.isna(roce) or roce >= 12.0)
            )

        for r in q_shp.itertuples(index=False):
            d = res.setdefault(r.sym, {
                "ann_sales_yoy": np.nan, "ann_pat_yoy": np.nan, "ann_d_opm": np.nan, "roce": np.nan,
                "opm_trough": False, "cwip_inflect": False, "qtr_ei_48d": False, "bank_native": False,
                "fii_dii_accum": False, "retail_crowd_warn": False, "fii_dii_chg_q": np.nan,
                "pat_yoy": np.nan, "sales_yoy": np.nan,
            })
            d["fii_dii_chg_q"] = float(r.fii_dii_chg_q) if pd.notna(r.fii_dii_chg_q) else np.nan
            d["fii_dii_accum"] = bool(pd.notna(r.fii_dii_chg_q) and r.fii_dii_chg_q >= 0.25)
            d["retail_crowd_warn"] = bool(pd.notna(r.holders_chg_q_pct) and r.holders_chg_q_pct >= 15.0)
    return res


def scan_universe(root: str = ROOT, as_of: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
    """Scan all liquid NSE stocks using local bhavcopy parquets + PIT fundamentals + V3-Cycle pulse."""
    nse = PE._load_local_nse_prices(root=root, max_months=18)
    if nse.empty:
        return pd.DataFrame(), ""
    if as_of is not None:
        nse = nse[nse["date"] <= pd.Timestamp(as_of).normalize()]
    if nse.empty:
        return pd.DataFrame(), ""

    last_dt = pd.Timestamp(nse["date"].max()).normalize()
    as_of_str = last_dt.strftime("%Y-%m-%d")

    nifty = PE.fetch_nifty(period="2y", root=root)
    if nifty.empty:
        n_ret63 = 0.0
    else:
        n_upto = nifty.loc[:last_dt]
        n_ret63 = float(n_upto.iloc[-1] / n_upto.iloc[-64] - 1.0) if len(n_upto) >= 64 else 0.0

    smap = PE._load_sub_industry_map(root)
    names = _load_name_map(root)
    cp_map = _load_cycle_pulse_map(root)
    hard_blocks = _load_surveillance_blocks(root)
    pit_map = _latest_pit_fundamentals_map(last_dt, root)

    rows = []
    # Restrict to stocks that traded on the latest session (or within last 3 days)
    recent_syms = set(nse[nse["date"] >= last_dt - pd.Timedelta(days=4)]["symbol"].unique())
    sub_nse = nse[nse["symbol"].isin(recent_syms)]

    for sym, g in sub_nse.groupby("symbol", sort=False):
        if sym in hard_blocks or len(g) < 130:
            continue
        g = g.set_index("date").sort_index()
        c = pd.to_numeric(g["close"], errors="coerce")
        h = pd.to_numeric(g["high"], errors="coerce")
        l = pd.to_numeric(g["low"], errors="coerce")
        o = pd.to_numeric(g["open"], errors="coerce")
        v = pd.to_numeric(g["volume"], errors="coerce")
        px = float(c.iloc[-1])
        if not np.isfinite(px) or px < MIN_PRICE:
            continue
        turn20 = float((c * v).tail(20).median() / 1e7)
        if not np.isfinite(turn20) or turn20 < MIN_TURN_CR:
            continue

        ma50 = float(c.tail(50).mean())
        ma100 = float(c.tail(100).mean())
        ma200 = float(c.tail(200).mean()) if len(c) >= 180 else np.nan
        hi252 = float(h.tail(252).max())
        d50 = (px / ma50 - 1.0) * 100.0
        d100 = (px / ma100 - 1.0) * 100.0
        d200 = (px / ma200 - 1.0) * 100.0 if np.isfinite(ma200) else np.nan
        dd52 = (px / hi252 - 1.0) * 100.0

        ret1 = (px / float(c.iloc[-2]) - 1.0) * 100.0 if len(c) >= 2 else 0.0
        ret3 = (px / float(c.iloc[-4]) - 1.0) * 100.0 if len(c) >= 4 else 0.0
        ret63 = (px / float(c.iloc[-64]) - 1.0) if len(c) >= 64 else np.nan
        rs63_pct = (ret63 - n_ret63) * 100.0 if np.isfinite(ret63) else np.nan

        # 1. Tight Spring Coil (VolComp)
        rng = (h - l) / c.replace(0, np.nan)
        r20 = float(rng.tail(20).mean())
        r63 = float(rng.tail(63).mean())
        vol_comp_ratio = round(r20 / r63, 3) if (np.isfinite(r20) and np.isfinite(r63) and r63 > 0) else np.nan
        vol_comp = bool(np.isfinite(vol_comp_ratio) and vol_comp_ratio <= 0.85 and dd52 >= -15.0 and px > ma100)

        # 2. Big Delivery Jump (Ignition_Thrust)
        vavg50 = float(v.iloc[-51:-1].mean()) if len(v) >= 51 else float(v.mean())
        vol_x = round(float(v.iloc[-1]) / vavg50, 2) if (np.isfinite(vavg50) and vavg50 > 0) else np.nan
        dlv_s = pd.to_numeric(g["deliv_pct"], errors="coerce") if "deliv_pct" in g.columns else pd.Series(dtype=float)
        dlv_now = float(dlv_s.iloc[-1]) if len(dlv_s) and pd.notna(dlv_s.iloc[-1]) else np.nan
        dlv_20m = float(dlv_s.iloc[-21:-1].median()) if len(dlv_s) >= 10 else np.nan
        deliv_boost = (
            (np.isfinite(dlv_now) and dlv_now >= 45.0)
            or (np.isfinite(dlv_now) and np.isfinite(dlv_20m) and dlv_20m > 0 and dlv_now >= 1.35 * dlv_20m)
        )
        ignition_thrust = bool(
            (ret1 >= 4.0 or ret3 >= 6.0)
            and np.isfinite(vol_x) and vol_x >= 2.0
            and deliv_boost
            and px >= float(o.iloc[-1])
        )

        # 3. 6-Month RS New High
        rs_126h = False
        if not nifty.empty and len(c) >= 126:
            n_al = nifty.reindex(c.index).ffill()
            rs_l = c / n_al.replace(0, np.nan)
            if pd.notna(rs_l.iloc[-1]) and rs_l.tail(126).notna().sum() >= 90:
                rs_126h = bool(rs_l.iloc[-1] >= rs_l.tail(126).max() * 0.992)

        # 4. Climax / Squat Warning (handle h == l upper/lower circuit locks cleanly)
        rng_last = float(h.iloc[-1]) - float(l.iloc[-1])
        if rng_last > 1e-6:
            cpos = (px - float(l.iloc[-1])) / rng_last
        else:
            cpos = 1.0 if ret1 >= 0.0 else 0.0
        squat = bool(np.isfinite(vol_x) and vol_x >= 2.0 and cpos <= 0.45)
        climax_warn = bool(np.isfinite(d200) and d200 >= 50.0 and (d50 >= 25.0 or squat))

        ind = smap.get(sym, "Unknown")
        cp = cp_map.get(ind.lower(), {})
        v3_state = cp.get("v3_state", "Unknown")
        sec_b50 = cp.get("b50", np.nan)

        pf = pit_map.get(sym, {})
        is_bank = _is_bank_sector(ind)
        qtr_ei = bool(pf.get("qtr_ei_48d", False))
        opm_trough = False if is_bank else bool(pf.get("opm_trough", False))
        cwip_inflect = False if is_bank else bool(pf.get("cwip_inflect", False))
        bank_native = bool(pf.get("bank_native", False)) if is_bank else False
        fii_dii_accum = bool(pf.get("fii_dii_accum", False))
        retail_warn = bool(pf.get("retail_crowd_warn", False))

        rows.append(dict(
            signal_date=as_of_str,
            ticker=f"{sym}.NS",
            symbol=sym,
            name=names.get(sym, sym),
            sub_industry=ind,
            signal_price=round(px, 2),
            turn_cr=round(turn20, 1),
            vol_comp=vol_comp,
            vol_comp_ratio=vol_comp_ratio,
            ignition_thrust=ignition_thrust,
            rs_126h=rs_126h,
            qtr_ei_48d=qtr_ei,
            opm_trough=opm_trough,
            cwip_inflect=cwip_inflect,
            bank_native=bank_native,
            fii_dii_accum=fii_dii_accum,
            retail_crowd_warn=retail_warn,
            climax_warn=climax_warn,
            deliv_pct=round(dlv_now, 1) if np.isfinite(dlv_now) else np.nan,
            vol_x=vol_x,
            rs63_pct=round(rs63_pct, 1) if np.isfinite(rs63_pct) else np.nan,
            dist_50dma=round(d50, 1),
            dist_100dma=round(d100, 1),
            dist_200dma=round(d200, 1) if np.isfinite(d200) else np.nan,
            dist_52wh=round(dd52, 1),
            v3_state=v3_state,
            sector_b50=round(sec_b50, 1) if np.isfinite(sec_b50) else np.nan,
            pat_yoy=round(pf.get("pat_yoy", np.nan), 1) if pd.notna(pf.get("pat_yoy")) else np.nan,
            sales_yoy=round(pf.get("sales_yoy", np.nan), 1) if pd.notna(pf.get("sales_yoy")) else np.nan,
            fii_dii_chg_q=round(pf.get("fii_dii_chg_q", np.nan), 2) if pd.notna(pf.get("fii_dii_chg_q")) else np.nan,
            _above_50_200=bool(px > ma50 and (not np.isfinite(ma200) or ma50 > ma200)),
        ))

    if not rows:
        return pd.DataFrame(), as_of_str

    df = pd.DataFrame(rows)

    # Compute Sleeping-Sector #1/#2 Leader (`dormant_leader`) cross-sectionally per sub-industry
    df["sec_rs_rank"] = df.groupby("sub_industry")["rs63_pct"].rank(ascending=False, method="min")
    df["sec_count"] = df.groupby("sub_industry")["symbol"].transform("count")
    sleeping_sec = (
        (df["sector_b50"].notna() & (df["sector_b50"] < 45.0))
        | df["v3_state"].isin(["HARD_EXIT", "SOFT_TRIM_50%", "START_v3"])
    )
    df["dormant_leader"] = (
        (df["sub_industry"] != "Unknown")
        & (df["sec_count"] >= 3)
        & sleeping_sec
        & (df["sec_rs_rank"] <= 2)
        & (df["rs63_pct"] > 0.0)
        & (df["dist_50dma"] > 0.0)
    )

    # Composite Winner Pattern Score (0 to 5 orthogonal pillars)
    p1 = df["vol_comp"].astype(int)
    p2 = df["dormant_leader"].astype(int)
    p3 = (df["ignition_thrust"] | df["rs_126h"]).astype(int)
    p4 = (df["qtr_ei_48d"] | df["opm_trough"] | df["cwip_inflect"] | df["bank_native"]).astype(int)
    p5 = (df["fii_dii_accum"] | (df["v3_state"].isin(["CLEAN_STAGE2", "START_v3"]) & df["_above_50_200"])).astype(int)
    df["winner_score"] = p1 + p2 + p3 + p4 + p5

    # Predicted Archetype + Discretionary Exit Watch + Plain-English Badges
    archetypes, exit_rules, badges_list = [], [], []
    for r in df.itertuples(index=False):
        eg = PE.exit_archetype_for_industry(r.sub_industry)
        exit_rules.append(f"{eg['archetype']}: {eg['rule']}")
        if r.dormant_leader:
            arch = "Sleeping_Sector_Leader"
        elif eg["archetype"].startswith("Cyclical"):
            arch = "Fast_Cyclical_Wave" if (r.ignition_thrust or r.vol_comp or r.opm_trough or r.qtr_ei_48d or r.cwip_inflect or r.bank_native) else "Watchlist_Momentum"
        elif (r.qtr_ei_48d or r.cwip_inflect or r.bank_native or r.vol_comp):
            arch = "Structural_Compounder"
        else:
            arch = "Watchlist_Momentum"
        archetypes.append(arch)

        b = []
        if r.vol_comp:
            b.append("🌀 Tight Coil")
        if r.dormant_leader:
            b.append("🌅 Sleeping-Sector #1")
        if r.ignition_thrust:
            b.append("🚀 Delivery Jump")
        if r.rs_126h:
            b.append("📈 6M RS High")
        if r.qtr_ei_48d:
            b.append("⚡ Qtr EI")
        if r.opm_trough:
            b.append("🧱 OPM Jump")
        if r.cwip_inflect:
            b.append("🏭 CWIP Capex")
        if r.bank_native:
            b.append("🏦 Bank Native")
        if r.fii_dii_accum:
            b.append("💼 FII+DII+")
        if r.retail_crowd_warn:
            b.append("⚠️ Retail Crowd")
        if r.climax_warn:
            b.append("🚨 Climax Warn")
        badges_list.append(" · ".join(b))

    df["predicted_archetype"] = archetypes
    df["exit_watch_rule"] = exit_rules
    df["badges"] = badges_list
    df = df.drop(columns=["_above_50_200", "sec_rs_rank", "sec_count"])
    df = df.sort_values(["winner_score", "climax_warn", "rs63_pct"], ascending=[False, True, False]).reset_index(drop=True)
    return df, as_of_str


def update_log(
    today_df: Optional[pd.DataFrame] = None,
    bar_date: Optional[pd.Timestamp] = None,
    root: str = ROOT,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Nightly EOD entry point: refresh latest radar snapshot + append new triggers + update forward returns."""
    as_of_arg = pd.Timestamp(bar_date).strftime("%Y-%m-%d") if bar_date is not None else None
    scan, as_of_str = scan_universe(root=root, as_of=as_of_arg)
    if scan.empty:
        return pd.DataFrame(columns=LOG_COLS), pd.DataFrame(columns=LOG_COLS)

    latest_path = os.path.join(root, RADAR_LATEST)
    os.makedirs(os.path.dirname(latest_path), exist_ok=True)
    scan.to_csv(latest_path, index=False)

    # Filter candidates worth logging into the self-learning ledger
    cand = scan[
        (scan["winner_score"] >= 3)
        | scan["dormant_leader"]
        | scan["ignition_thrust"]
        | (scan["vol_comp"] & (scan["winner_score"] >= 2))
    ].copy()
    cand = cand[~cand["climax_warn"]].copy()

    log_path = os.path.join(root, RADAR_LOG)
    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        log_df = pd.read_csv(log_path)
        for col in LOG_COLS:
            if col not in log_df.columns:
                log_df[col] = np.nan
    else:
        log_df = pd.DataFrame(columns=LOG_COLS)

    # Cooldown check: do not re-log same ticker within LOG_COOLDOWN_DAYS
    last_logged: Dict[str, pd.Timestamp] = {}
    if not log_df.empty:
        dt_s = pd.to_datetime(log_df["signal_date"], errors="coerce")
        for tk, dt in zip(log_df["ticker"], dt_s):
            if pd.notna(dt) and (tk not in last_logged or dt > last_logged[tk]):
                last_logged[tk] = dt

    as_of_ts = pd.Timestamp(as_of_str)
    new_rows = []
    for _, r in cand.iterrows():
        tk = r["ticker"]
        prev_dt = last_logged.get(tk)
        if prev_dt is not None and (as_of_ts - prev_dt).days < LOG_COOLDOWN_DAYS:
            continue
        row = {col: r.get(col, np.nan) for col in LOG_COLS}
        row["current_price"] = r["signal_price"]
        row["return_since_signal"] = 0.0
        row["status"] = "ACTIVE"
        new_rows.append(row)

    new_df = pd.DataFrame(new_rows, columns=LOG_COLS) if new_rows else pd.DataFrame(columns=LOG_COLS)
    if not new_df.empty:
        log_df = new_df.copy() if log_df.empty else pd.concat([log_df, new_df], ignore_index=True)

    # Refresh live prices & 5/21/63/126-session outcomes from close_panel / scan
    if not log_df.empty:
        px_map = dict(zip(scan["ticker"], scan["signal_price"]))
        if today_df is not None and not today_df.empty and "ticker" in today_df.columns:
            pcol = "currentPrice" if "currentPrice" in today_df.columns else ("price" if "price" in today_df.columns else None)
            if pcol:
                for tk, pv in zip(today_df["ticker"], pd.to_numeric(today_df[pcol], errors="coerce")):
                    if pd.notna(pv) and pv > 0:
                        px_map[str(tk)] = float(pv)

        # Use signal_scorecard.price_panel for exact historical session offsets (5 / 21 / 63 / 126)
        try:
            from utils import signal_scorecard as sc
            P, _ = sc.price_panel(root)
        except Exception:
            P = pd.DataFrame()

        idx = P.index if not P.empty else pd.DatetimeIndex([])
        for i, r in log_df.iterrows():
            tk = str(r["ticker"])
            sp = float(r["signal_price"]) if pd.notna(r["signal_price"]) else np.nan
            cp = px_map.get(tk)
            if cp and np.isfinite(sp) and sp > 0:
                log_df.at[i, "current_price"] = round(cp, 2)
                log_df.at[i, "return_since_signal"] = round((cp / sp - 1.0) * 100.0, 2)
            if len(idx) and tk in P.columns and pd.notna(r["signal_date"]):
                sd = pd.Timestamp(r["signal_date"]).normalize()
                pos = int(idx.searchsorted(sd))
                if pos < len(idx) and (idx[pos] - sd).days <= 5:
                    p0 = P[tk].iloc[pos]
                    if pd.notna(p0) and p0 > 0:
                        for h in (5, 21, 63, 126):
                            if pos + h < len(idx):
                                ph = P[tk].iloc[pos + h]
                                if pd.notna(ph) and ph > 0:
                                    log_df.at[i, f"ret_{h}d"] = round((ph / p0 - 1.0) * 100.0, 2)

        log_df = log_df[LOG_COLS]
        log_df.to_csv(log_path, index=False)

    return log_df, new_df


def lookup_symbol(symbol: str, root: str = ROOT) -> Dict[str, Any]:
    """Fast lookup of Winner Pattern Fingerprint for Stock Report / Expert Council / MCP."""
    sym = PE.bare_sym(symbol)
    p = os.path.join(root, RADAR_LATEST)
    if not os.path.exists(p):
        return {"found": False, "symbol": sym}
    try:
        df = pd.read_csv(p)
        hit = df[df["symbol"].astype(str).str.upper() == sym]
        if hit.empty:
            return {"found": False, "symbol": sym}
        r = hit.iloc[0].to_dict()
        # Always compute live exit_watch_rule from canonical pattern_engine mapping (never stale CSV!)
        eg = PE.exit_archetype_for_industry(str(r.get("sub_industry") or ""))
        r["exit_watch_rule"] = f"{eg['archetype']}: {eg['rule']}"
        r["found"] = True
        return r
    except Exception:
        return {"found": False, "symbol": sym}


def telegram_summary(new_df: pd.DataFrame, max_names: int = 5) -> str:
    """Concise plain-English Telegram section for high-conviction (≥3/5) Winner Radar hits."""
    if new_df is None or new_df.empty:
        return ""
    top = new_df[pd.to_numeric(new_df["winner_score"], errors="coerce") >= 3].copy()
    if top.empty:
        return ""
    top = top.sort_values(["winner_score", "rs63_pct"], ascending=[False, False]).head(max_names)
    lines = ["<b>🎯 Winner Archetype Radar (Score ≥ 3/5)</b>"]
    for r in top.itertuples(index=False):
        sym = PE.bare_sym(r.ticker)
        arch_lbl = str(r.predicted_archetype).replace("_", " ") if pd.notna(r.predicted_archetype) else "—"
        badge_lbl = str(r.badges) if pd.notna(r.badges) else ""
        lines.append(
            f"• <b>{sym}</b> ({int(r.winner_score)}/5 · {arch_lbl}) "
            f"₹{float(r.signal_price):,.1f} | {badge_lbl}"
        )
    return "\n".join(lines)


def learning_summary(root: str = ROOT) -> pd.DataFrame:
    """Self-learning attribution table: how each archetype and signal is performing live."""
    p = os.path.join(root, RADAR_LOG)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return pd.DataFrame()
    df = pd.read_csv(p)
    if df.empty:
        return pd.DataFrame()
    slices = [("All Logged Radar Hits", df)]
    for arch in ("Sleeping_Sector_Leader", "Fast_Cyclical_Wave", "Structural_Compounder"):
        sub = df[df["predicted_archetype"] == arch]
        if not sub.empty:
            slices.append((f"Archetype: {arch.replace('_', ' ')}", sub))
    for col, lbl in (
        ("vol_comp", "Signal: Tight Spring Coil (VolComp)"),
        ("dormant_leader", "Signal: First Leader in Sleeping Sector"),
        ("ignition_thrust", "Signal: Big Delivery Jump"),
        ("qtr_ei_48d", "Signal: Quarterly Earnings Jump (+48d)"),
    ):
        if col in df.columns:
            sub = df[df[col].astype(str).str.lower() == "true"]
            if not sub.empty:
                slices.append((lbl, sub))
    hi = df[pd.to_numeric(df["winner_score"], errors="coerce") >= 3]
    if not hi.empty:
        slices.append(("High Conviction (Score ≥ 3/5)", hi))

    out = []
    for name, sub in slices:
        r21 = pd.to_numeric(sub.get("ret_21d"), errors="coerce").dropna()
        r63 = pd.to_numeric(sub.get("ret_63d"), errors="coerce").dropna()
        r_now = pd.to_numeric(sub.get("return_since_signal"), errors="coerce").dropna()
        out.append({
            "Group": name,
            "Logged": len(sub),
            "Live Avg %": round(float(r_now.mean()), 1) if len(r_now) else np.nan,
            "Live Win %": round(float((r_now > 0).mean() * 100), 0) if len(r_now) else np.nan,
            "21d Med %": round(float(r21.median()), 1) if len(r21) else np.nan,
            "21d n": len(r21),
            "63d Med %": round(float(r63.median()), 1) if len(r63) else np.nan,
            "63d n": len(r63),
        })
    return pd.DataFrame(out)


if __name__ == "__main__":
    log_df, new_df = update_log()
    print(f"[winner_radar] logged={len(log_df)} total, {len(new_df)} new today.")
    if not new_df.empty:
        print(new_df[["ticker", "winner_score", "predicted_archetype", "badges"]].head(15).to_string(index=False))
