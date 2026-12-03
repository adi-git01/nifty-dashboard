"""Post-Debate Locked 15-Parameter 5-Pillar Cycle Pulse Engine (v2 Calibrated).

Applies the exact unanimous judicial fixes from the 3-PhD Adversarial Debate directly onto
the verified raw 63-bucket telemetry in sub_industry_5pillar_pulse_2026_12_02.csv:
  1. 15-Parameter Parsimonious Core (PhD 3): 4 P1 + 3 P2 + 4 P3 + 3 P4 + 1 P5 Macro
  2. Calibrated BFSI_1F Weighted Average (PhD 3): parity with STD_1N (50 +/- 28) + sub-type ROA anchors
  3. Fixed 6-State Precedence Machine (PhD 1 + PhD 3): STAGE_2A_FRESH (washage<=180 + d21_b200>=15),
     STAGE_1B_BASE_TIGHTENING hoisted above S4/S3, closed STAGE_2B fallback leak (b50>=48 & b_spread>-15)
  4. Decoupled Cycle_Fall_Risk + PhD 2 Blind-Spot Closures (Realty, Pharma b_spread -21pp, Entertainment 49.5x)
  5. OI/PBT Soft Warning vs Hard Cash/Bubble Veto Split + n_liq >= 4 Actionable Guard
"""
import json
import os
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE  # noqa: E402
FAMILY_WEIGHTS = {
    "Credit & Financial Cycles": (0.35, 0.25, 0.20, 0.20),
    "Commodity & Raw-Material Cyclicals": (0.20, 0.25, 0.35, 0.20),
    "Chemicals, Agri & Materials Processing": (0.25, 0.25, 0.30, 0.20),
    "Capex, Infrastructure, Defense & Industrials": (0.35, 0.15, 0.35, 0.15),
    "Autos, Mobility & Transport": (0.30, 0.20, 0.30, 0.20),
    "Pharma, Healthcare & Tech Exports": (0.35, 0.25, 0.20, 0.20),
    "Real Estate & Consumer Discretionary": (0.20, 0.20, 0.35, 0.25),
    "Dairy, Staples, Telecom & Diversified": (0.35, 0.25, 0.25, 0.15),
}


def clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v))) if np.isfinite(v) else np.nan


def pct_rank(s: pd.Series, higher_is_better: bool = True, neutral: float = 50.0) -> pd.Series:
    v = s.replace([np.inf, -np.inf], np.nan)
    if v.notna().sum() < 3:
        return pd.Series(neutral, index=s.index)
    r = v.rank(pct=True, method="average") * 100.0
    if not higher_is_better:
        r = 100.0 - r
    return r.fillna(neutral)


def main() -> None:
    df = pd.read_csv(os.path.join(STORE, "sub_industry_5pillar_pulse_2026_12_02.csv"))

    # --- 1. Pillar 1 (Locked 4-Param STD_1N + Calibrated BFSI_1F + Split OI/PBT vs Quality Veto) ---
    p1_std = (
        0.35 * pct_rank(df["dopm_yoy"], True)
        + 0.25 * pct_rank(df["droce_ttm"], True)
        + 0.20 * pct_rank(df["sales_accel"], True)
        + 0.20 * pct_rank(df["d_debt_to_op"], False)
    )
    p1_realty = (
        0.40 * pct_rank(df["cfo_mcap_pct"], True)
        + 0.25 * pct_rank(df["cfo_yoy_pos_pct"], True)
        + 0.20 * pct_rank(df["bor_yoy_pct"], False)
        + 0.15 * pct_rank(df["bs_net_dir"], True)
    )
    p1_telecom = (
        0.35 * pct_rank(df["dopm_yoy"], True)
        + 0.25 * pct_rank(df["sales_yoy"], True)
        + 0.25 * pct_rank(df["d_debt_to_op"], False)
        + 0.15 * pct_rank(df["bs_net_dir"], True)
    )
    p1_bfsi = pd.Series(50.0, index=df.index)
    for i, r in df.iterrows():
        if r["engine_mode"] == "BFSI_1F":
            roa_0 = 2.2 if r["sub_industry"] in ("Finance", "MFI_Microfinance") else 1.1
            terms = []
            if np.isfinite(r["nii_yoy"]):
                terms.append((0.22, clip((r["nii_yoy"] - 12.0) / 18.0, -1.0, 1.0)))
            if np.isfinite(r["dnim_bps"]):
                terms.append((0.16, clip(r["dnim_bps"] / 30.0, -1.0, 1.0)))
            if np.isfinite(r["roa_ttm"]):
                terms.append((0.16, clip((r["roa_ttm"] - roa_0) / 1.0, -1.0, 1.0)))
            if np.isfinite(r["dgnpa_yoy"]):
                terms.append((0.24, clip(-r["dgnpa_yoy"] / 1.0, -1.0, 1.0)))
            if np.isfinite(r["dnnpa_qoq"]):
                terms.append((0.10, clip(-r["dnnpa_qoq"] / 0.30, -1.0, 1.0)))
            if np.isfinite(r["bs_net_dir"]):
                terms.append((0.12, clip(r["bs_net_dir"] / 50.0, -1.0, 1.0)))
            wsum = sum(w for w, _ in terms)
            vbar = sum(w * v for w, v in terms) / wsum if wsum > 0 else 0.0
            p1_bfsi.loc[i] = clip(50.0 + 28.0 * vbar, 20.0, 80.0)

    p1_raw = np.where(
        df["engine_mode"] == "BFSI_1F", p1_bfsi,
        np.where(df["engine_mode"] == "REALTY_CFO", p1_realty,
                 np.where(df["engine_mode"] == "TELECOM_FCF", p1_telecom, p1_std))
    )

    # Split Hard Quality Veto vs Soft OI Float Warning (PhD 3)
    p1_hard_veto = []
    oi_soft_warn = []
    veto_notes = []
    for _, r in df.iterrows():
        hv = False
        sw = False
        notes = []
        if r["engine_mode"] == "STD_1N":
            ccr = r["ccr_1y"]
            deb = r["ddeb_yoy"]
            oi = r["oi_to_pbt"]
            d2op = r["debt_to_op"]
            if np.isfinite(ccr) and ccr < 0.55 and np.isfinite(deb) and deb >= 10.0:
                hv = True
                notes.append(f"CCR={ccr:.2f}&Deb+{deb:.0f}d")
            if np.isfinite(oi) and oi > 30.0:
                if (np.isfinite(ccr) and ccr < 0.55) or (np.isfinite(d2op) and d2op >= 2.0):
                    hv = True
                    notes.append(f"OI/PBT={oi:.0f}%+WeakCash")
                else:
                    sw = True
                    notes.append(f"OI_FLOAT({oi:.0f}%)")
            if np.isfinite(r["sales_yoy"]) and r["sales_yoy"] < -5.0 and (not np.isfinite(r["dopm_yoy"]) or r["dopm_yoy"] <= 0.0):
                hv = True
                notes.append(f"SalesYoY={r['sales_yoy']:.1f}%")
        elif r["engine_mode"] == "BFSI_1F":
            if np.isfinite(r["dgnpa_yoy"]) and r["dgnpa_yoy"] > 0.50:
                hv = True
                notes.append(f"GNPA+{r['dgnpa_yoy']:.2f}pp")
            if np.isfinite(r["dnnpa_qoq"]) and r["dnnpa_qoq"] > 0.20:
                hv = True
                notes.append(f"NNPA_QoQ+{r['dnnpa_qoq']:.2f}pp")
        p1_hard_veto.append(hv)
        oi_soft_warn.append(sw)
        veto_notes.append("; ".join(notes))

    df["p1_quality_veto"] = p1_hard_veto
    df["oi_float_warn"] = oi_soft_warn
    df["P1_v2"] = np.where(df["p1_quality_veto"], np.minimum(p1_raw * 0.70, 38.0),
                           np.where(df["oi_float_warn"], np.maximum(p1_raw - 5.0, 15.0), p1_raw))

    # --- 2. Pillar 2 (Locked 3-Param Core + OOS Fallback + Paradox Immunity + Bubble/Peak Caps) ---
    r_cmp = pct_rank(df["cmp_capw"], False)
    r_gap = pct_rank(df["pb_roe_gap"], False)
    r_pbz = pct_rank(df["pb_z6y"], False)
    r_evg = pct_rank(df["ev_gb"], False)
    r_ev5 = pct_rank(df["ev_op5y"], False)

    p2_core = 0.45 * r_cmp + 0.35 * r_gap + 0.20 * r_pbz
    p2_oos = 0.50 * r_gap + 0.50 * r_pbz
    p2_trough = 0.40 * r_pbz + 0.30 * r_evg + 0.30 * r_ev5
    df["P2_v2"] = np.where(df["cyc_trough_paradox"], np.maximum(p2_trough, 62.0),
                           np.where(df["oos_fallback"], p2_oos, p2_core))
    df["P2_v2"] = np.where(df["val_bubble_cap"], np.minimum(df["P2_v2"], 20.0), df["P2_v2"])
    df["P2_v2"] = np.where(df["cyc_peak_trap"], np.minimum(df["P2_v2"], 22.0), df["P2_v2"])

    # --- 3. Pillar 3 (Locked 4-Param Core + Fixed 6-State Precedence Machine) ---
    stages = []
    for _, r in df.iterrows():
        d200 = r["dist_dma200"]
        sl21 = r["slope200_21d"]
        b200 = r["b200_now"]
        b50 = r["b50_now"]
        bsp = r["b_spread"]
        d21_b200 = r["d21_b200"]
        mrs = r["mrs_now"]
        rs50 = r["rs_above50"]
        rs63 = r["rs_63"]
        dd52 = r["dd_52w"]
        min180 = r["min_b200_180"]
        wage = r["washout_age"]
        thr = r["b200_thrust"]
        vr = r["vol_ratio"]
        t1 = bool(r["tier1_stealth_s3"])
        t2 = bool(r["tier2_climax_s3"])

        is_s2a = bool(
            np.isfinite(d200) and (0.0 <= d200 <= 14.0)
            and np.isfinite(sl21) and (sl21 >= -0.25)
            and np.isfinite(b200) and b200 >= 50.0
            and np.isfinite(b50) and b50 >= 55.0
            and np.isfinite(bsp) and bsp >= -5.0
            and rs50 == 1 and np.isfinite(mrs) and mrs > 0.0 and np.isfinite(rs63) and rs63 > 0.0
            and np.isfinite(dd52) and dd52 >= -10.0
            and np.isfinite(min180) and min180 <= 35.0
            and (
                (wage <= 126 and np.isfinite(thr) and thr >= 20.0)
                or (wage <= 180 and np.isfinite(d21_b200) and d21_b200 >= 15.0)
            )
        )
        is_s1b = bool(
            np.isfinite(d200) and (-6.0 <= d200 <= 3.0)
            and np.isfinite(sl21) and (sl21 >= -0.75)
            and np.isfinite(b50) and b50 >= 45.0
            and np.isfinite(bsp) and bsp >= 10.0
            and (not np.isfinite(vr) or vr <= 0.95)
            and not t1
        )

        if is_s2a:
            st = "STAGE_2A_FRESH"
        elif is_s1b:
            st = "STAGE_1B_BASE_TIGHTENING"
        elif np.isfinite(d200) and d200 < 0.0 and ((np.isfinite(b200) and b200 < 40.0) or (np.isfinite(sl21) and sl21 < -0.50)):
            st = "STAGE_4_DOWNCYCLE"
        elif t1 or t2 or (np.isfinite(d200) and d200 > 0.0 and ((np.isfinite(b200) and b200 < 45.0) or (np.isfinite(b50) and b50 < 45.0) or (np.isfinite(bsp) and bsp <= -15.0))) or (np.isfinite(d200) and d200 <= 0.0 and np.isfinite(b200) and b200 >= 40.0 and np.isfinite(sl21) and sl21 <= 0.0):
            st = "STAGE_3_STEALTH_DISTRIBUTION"
        elif np.isfinite(d200) and d200 > 0.0 and np.isfinite(sl21) and sl21 > 0.0 and np.isfinite(b200) and b200 >= 50.0 and np.isfinite(b50) and b50 >= 48.0 and np.isfinite(bsp) and bsp > -15.0 and (rs50 == 1 or (np.isfinite(rs63) and rs63 >= 0.0)):
            st = "STAGE_2B_RUNWAY"
        else:
            st = "STAGE_1A_WASHOUT"
        stages.append(st)

    df["stage_v2_locked"] = stages
    p3_raw = (
        0.35 * pct_rank(df["rs_struct"], True)
        + 0.25 * pct_rank(df["b200_now"], True)
        + 0.20 * pct_rank(df["b_spread"], True)
        + 0.20 * pct_rank(df["slope200_21d"], True)
    )
    st_mult = df["stage_v2_locked"].map({
        "STAGE_2A_FRESH": 1.10,
        "STAGE_2B_RUNWAY": 1.00,
        "STAGE_1B_BASE_TIGHTENING": 0.80,
        "STAGE_1A_WASHOUT": 0.45,
        "STAGE_3_STEALTH_DISTRIBUTION": 0.35,
        "STAGE_4_DOWNCYCLE": 0.10,
    }).fillna(0.50)
    df["P3_v2"] = (p3_raw * st_mult).clip(0.0, 100.0)
    df["P3_v2"] = np.where(df["stage_v2_locked"] == "STAGE_3_STEALTH_DISTRIBUTION", np.minimum(df["P3_v2"], 35.0), df["P3_v2"])

    # --- 4. Pillar 4 (Locked 4-Param Core: signed_dacc_20, dinst_2q, handover_idx, pit_pead_net90) ---
    df["P4_v2"] = (
        0.25 * pct_rank(df["signed_dacc_20"], True)
        + 0.25 * pct_rank(df["dinst_2q"], True)
        + 0.25 * pct_rank(df["handover_idx"], False)
        + 0.25 * pct_rank(df["pit_pead_net90"], True)
    )

    # --- 5. Pillar 5 Composite, Decoupled Cycle_Fall_Risk & Locked 5-Verdict Decision Matrix ---
    cs_list, fr_list, vd_list, fl_list = [], [], [], []
    for i, r in df.iterrows():
        wf, wv, wt, wfl = FAMILY_WEIGHTS.get(r["family"], (0.25, 0.25, 0.30, 0.20))
        if r["sub_industry"] == "Realty":
            wf, wv, wt, wfl = (0.15, 0.20, 0.40, 0.25)

        p1, p2, p3, p4 = float(r["P1_v2"]), float(r["P2_v2"]), float(r["P3_v2"]), float(r["P4_v2"])
        pm = clip(float(r["p5_macro_mod"]), -7.5, 7.5)
        st = r["stage_v2_locked"]

        cs = wf * p1 + wv * p2 + wt * p3 + wfl * p4 + pm
        if st == "STAGE_2A_FRESH" and not r["p1_quality_veto"] and not r["val_bubble_cap"]:
            cs += 5.0
        if r["val_bubble_cap"] or r["cyc_peak_trap"]:
            cs = min(cs, 48.0)
        if st == "STAGE_4_DOWNCYCLE":
            cs = min(cs, 42.0)
        if st == "STAGE_3_STEALTH_DISTRIBUTION":
            cs = min(cs, 48.0)
        cs = clip(cs, 0.0, 100.0)

        # Decoupled Cycle_Fall_Risk (0-100): purely rollover / bubble / distribution hazard (NO S4 bleed or P1 veto double-count!)
        fr = 10.0
        fl = []
        if r["tier2_climax_s3"]:
            fr += 30.0
            fl.append("TIER2_CLIMAX_S3")
        elif r["tier1_stealth_s3"]:
            fr += 24.0
            fl.append("TIER1_STEALTH_S3")
        elif st == "STAGE_3_STEALTH_DISTRIBUTION":
            fr += 18.0
            if np.isfinite(r["b_spread"]) and r["b_spread"] <= -15.0:
                fl.append(f"STEALTH_BSPREAD({r['b_spread']:+.1f}pp)")
            else:
                fl.append("STAGE3_DIST")
        if r["ad_bear_div"] == 1:
            fr += 6.0
            fl.append("AD_BEAR_DIV")
        if np.isfinite(r["ew_minus_tw_63"]) and r["ew_minus_tw_63"] <= -5.0 and np.isfinite(r["dist_dma200"]) and r["dist_dma200"] > 0:
            fr += 5.0
            fl.append(f"NARROW_TOP({r['ew_minus_tw_63']:.1f}%)")

        # Valuation overheat (including PhD 2 soft-bubble closure for 48-55x PE + Gap>=30pp like Entertainment!)
        if r["val_bubble_cap"]:
            fr += 24.0
            fl.append(f"BUBBLE_CAP(PE={r['med_pe']:.0f}x,Gap={r['pb_roe_gap']:+.0f}pp)")
        elif np.isfinite(r["med_pe"]) and r["med_pe"] >= 48.0 and np.isfinite(r["pb_roe_gap"]) and r["pb_roe_gap"] >= 30.0:
            fr += 14.0
            fl.append(f"NEAR_BUBBLE(PE={r['med_pe']:.0f}x,Gap={r['pb_roe_gap']:+.0f}pp)")
        if r["cyc_peak_trap"]:
            fr += 20.0
            fl.append(f"PEAK_LOW_PE(PE={r['med_pe']:.1f}x,OPM_P={r['opm_rank12']:.0f}%)")
        if np.isfinite(r["pb_z6y"]) and r["pb_z6y"] >= 1.2:
            fr += 8.0
            fl.append(f"PB_Z6Y={r['pb_z6y']:+.2f}")
        if np.isfinite(r["derate_pct"]) and r["derate_pct"] >= 55.0:
            fr += 6.0
            fl.append(f"DERATE={r['derate_pct']:.0f}%")

        # Flow / Retail Handover / Peak Margin / OOS Fundamental Rot (PhD 2 Realty closure!)
        if np.isfinite(r["handover_idx"]) and r["handover_idx"] >= 0.20:
            fr += min(14.0, r["handover_idx"] * 22.0)
            fl.append(f"HANDOVER({r['handover_idx']:.2f})")
        if np.isfinite(r["dinst_2q"]) and r["dinst_2q"] <= -0.15 and np.isfinite(r["dist_dma200"]) and r["dist_dma200"] > 0:
            fr += 6.0
            fl.append(f"INST_SELL({r['dinst_2q']:+.2f}pp)")
        if np.isfinite(r["t2t_heat_63"]) and r["t2t_heat_63"] >= 20.0:
            fr += 5.0
            fl.append(f"T2T_HEAT({r['t2t_heat_63']:.0f}%)")
        if np.isfinite(r["opm_rank12"]) and r["opm_rank12"] >= 80.0 and np.isfinite(r["dopm_qoq"]) and r["dopm_qoq"] <= 0.0:
            fr += 7.0
            fl.append(f"OPM_PEAK({r['opm_rank12']:.0f}%)")
        if r["oos_fallback"] and p1 < 35.0 and np.isfinite(r["sales_accel"]) and r["sales_accel"] <= -10.0:
            fr += 10.0
            fl.append(f"OOS_FUND_ROT(Accel={r['sales_accel']:+.1f}pp)")
        if pm <= -5.0:
            fr += 6.0
            fl.append(f"MACRO_SHOCK({pm:+.1f})")
        if r["p1_quality_veto"]:
            fl.append(f"P1_VETO({veto_notes[i]})")
        elif r["oi_float_warn"]:
            fl.append(veto_notes[i])
        if r["n_liq"] < 4:
            fl.append("TINY_N")
        elif r["n_liq"] < 6:
            fl.append("SMALL_N")

        fr = clip(fr, 0.0, 100.0)

        # Locked 5-Verdict Precedence Matrix (PhD 3)
        n_ok = int(r["n_liq"]) >= 4
        if r["val_bubble_cap"] or r["cyc_peak_trap"] or (st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and fr >= 52.0) or (st == "STAGE_3_STEALTH_DISTRIBUTION" and fr >= 44.0):
            vd = "LATE_CYCLE_TRIM_ALERT"
        elif n_ok and st == "STAGE_2A_FRESH" and cs >= 58.0 and p1 >= 50.0 and (not r["p1_quality_veto"]) and fr < 45.0:
            vd = "PRIME_CYCLE_START"
        elif n_ok and st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and cs >= 55.0 and p1 >= 45.0 and (not r["p1_quality_veto"]) and fr < 52.0:
            vd = "RIDE_MID_UPCYCLE"
        elif n_ok and st in ("STAGE_1B_BASE_TIGHTENING", "STAGE_1A_WASHOUT", "STAGE_4_DOWNCYCLE") and (not r["p1_quality_veto"]) and ((p1 >= 48.0 and p2 >= 60.0) or (st == "STAGE_1B_BASE_TIGHTENING" and p2 >= 55.0)):
            vd = "DEEP_TROUGH_WATCH"
        elif st == "STAGE_4_DOWNCYCLE":
            vd = "STAGE4_AVOID"
        else:
            vd = "NEUTRAL_MIXED"

        cs_list.append(round(cs, 1))
        fr_list.append(round(fr, 1))
        vd_list.append(vd)
        fl_list.append(" | ".join(fl))

    df["P1_v2"] = df["P1_v2"].round(1)
    df["P2_v2"] = df["P2_v2"].round(1)
    df["P3_v2"] = df["P3_v2"].round(1)
    df["P4_v2"] = df["P4_v2"].round(1)
    df["Cycle_Start_v2"] = cs_list
    df["Cycle_Fall_v2"] = fr_list
    df["Verdict_v2"] = vd_list
    df["Flags_v2"] = fl_list

    df = df.sort_values(["Cycle_Start_v2", "Cycle_Fall_v2"], ascending=[False, True]).reset_index(drop=True)
    out_csv = os.path.join(STORE, "sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv")
    df.to_csv(out_csv, index=False)

    print("=== V2 LOCKED 15-PARAMETER 5-PILLAR SCOREBOARD (POST 3-PhD DEBATE) ===")
    print("Stage V2 Locked Counts:", df["stage_v2_locked"].value_counts().to_dict())
    print("Verdict V2 Counts     :", df["Verdict_v2"].value_counts().to_dict())
    print(f"Corr(Cycle_Start_v2, Cycle_Fall_v2) = {df['Cycle_Start_v2'].corr(df['Cycle_Fall_v2']):.3f} (was -0.702!)")
    print(f"P1_v2 STD_1N mean={df[df['engine_mode']=='STD_1N']['P1_v2'].mean():.1f}, BFSI_1F mean={df[df['engine_mode']=='BFSI_1F']['P1_v2'].mean():.1f} (was 45.6 vs 78.3!)")

    cols = ["sub_industry", "n_liq", "stage_v2_locked", "P1_v2", "P2_v2", "P3_v2", "P4_v2", "p5_macro_mod", "Cycle_Start_v2", "Cycle_Fall_v2", "Verdict_v2", "Flags_v2"]
    print("\n--- TARGET-8 LOCKED V2 ---")
    print(df[df["is_target_8"]][cols].to_string(index=False))

    print("\n--- ALL PRIME_CYCLE_START & RIDE_MID_UPCYCLE (n>=4) ---")
    print(df[df["Verdict_v2"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])][cols].to_string(index=False))

    print("\n--- ALL DEEP_TROUGH_WATCH (n>=4) ---")
    print(df[df["Verdict_v2"] == "DEEP_TROUGH_WATCH"][cols].to_string(index=False))

    print("\n--- TOP 15 LATE_CYCLE_TRIM_ALERT / HIGHEST FALL RISK (n>=4) ---")
    print(df[df["n_liq"] >= 4].sort_values("Cycle_Fall_v2", ascending=False).head(15)[cols].to_string(index=False))

    print("\n--- BLIND-SPOT CHECK (Realty, Pharma, Entertainment, Textiles, Ind Mfg, Cap Mkts) ---")
    chk = ["Realty", "Pharmaceuticals & Biotechnology", "Entertainment", "Textiles & Apparels", "Industrial Manufacturing", "Capital Markets", "Insurance", "Beverages", "Transport Infrastructure"]
    print(df[df["sub_industry"].isin(chk)][cols].to_string(index=False))


if __name__ == "__main__":
    main()
