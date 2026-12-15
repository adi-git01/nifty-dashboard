"""
Phase 4 — Failure-mode autopsy + novel-feature incremental lift + exit discovery.

(A) Autopsy: winners where the best existing entry signal captured < 0.5 (missed/late).
(B) Entry lift: add each novel atom as an AND-filter on the noisy existing signals
    (sig_patA / sig_patB / sig_ts_up) -> does precision rise while capture holds?
(C) Exit discovery: evaluate exit atoms by median giveback & lag vs a trend<50 baseline.
"""
import numpy as np
import pandas as pd
import config as C
import audit as A
import capture as CAP


def main():
    p, w, k = A.load()
    E, Kc, n_win = A.build_eval_frames(p, w, k)
    n_ctrl = k.shape[0]
    Eatom = {nm: fn(E) for nm, fn in {**A.ENTRY_ATOMS, **A.EXIT_ATOMS}.items()}
    Katom = {nm: fn(Kc) for nm, fn in {**A.ENTRY_ATOMS, **A.EXIT_ATOMS}.items()}
    for s in A.EXISTING_ENTRY:
        Eatom[s] = E[s] == 1; Katom[s] = Kc[s] == 1

    # ---------- (A) Failure-mode autopsy ----------
    base_sigs = ["sig_patA", "sig_patB", "sig_ts_up", "sig_rs_div"]
    cap_by_win = {}
    for s in base_sigs:
        sub = E[Eatom[s]]
        if sub.empty:
            continue
        first = sub.sort_values("date").groupby("win_id")["capture_if_entry"].first()
        cap_by_win[s] = first
    capdf = pd.DataFrame(cap_by_win)
    best = capdf.max(axis=1).rename("best_existing_capture")
    wj = w.join(best, how="left")
    wj["best_existing_capture"] = wj["best_existing_capture"].fillna(0.0)
    gaps = wj[wj["best_existing_capture"] < 0.5].copy()
    autopsy = (gaps.groupby(["archetype"])
               .agg(n_gap=("ticker", "size"), med_gain=("gain_pct", "median"),
                    med_best_cap=("best_existing_capture", "median")).reset_index())
    gaps.sort_values("gain_pct", ascending=False)[
        ["ticker", "sub_industry", "archetype", "trough_date", "peak_date", "gain_pct", "best_existing_capture"]
    ].to_csv("outputs/failure_autopsy.csv", index=False)
    print("=== (A) Capture-gap autopsy (best existing entry captured <50% of move) ===")
    print(f"{len(gaps)}/{len(w)} winners are capture-gaps")
    print(autopsy.to_string(index=False))

    # ---------- (B) Incremental entry lift: existing signal + novel filter ----------
    def score(emask, kmask):
        sub = E[emask]
        fire = sub["win_id"].nunique() / n_win
        cap = sub.sort_values("date").groupby("win_id")["capture_if_entry"].first().median() if not sub.empty else np.nan
        fp = Kc[kmask]["ctrl_id"].nunique() / n_ctrl
        return fire, cap, fp

    novel = ["rs_leads_price", "base_compressed", "pocket_pivot", "sector_thrust>10",
             "ud_vol_asym>1.2", "sector_leader", "rs_accel>0", "comp_rs>0"]
    lift = []
    for base in ["sig_patA", "sig_patB", "sig_ts_up"]:
        bf, bc, bfp = score(Eatom[base], Katom[base])
        lift.append(dict(signal=base, filter="(none)", fire_rate=round(bf, 3),
                         med_capture=round(bc, 3), fp_rate=round(bfp, 3),
                         snr=round(bf / bfp, 2) if bfp > 0 else np.nan))
        for nv in novel:
            em = Eatom[base] & Eatom[nv]; km = Katom[base] & Katom[nv]
            f, c, fp = score(em, km)
            if f < 0.05:
                continue
            lift.append(dict(signal=base, filter="+ " + nv, fire_rate=round(f, 3),
                             med_capture=round(c, 3) if pd.notna(c) else np.nan,
                             fp_rate=round(fp, 3), snr=round(f / fp, 2) if fp > 0 else np.nan))
    liftdf = pd.DataFrame(lift)
    liftdf.to_csv("outputs/feature_lift.csv", index=False)
    print("\n=== (B) Incremental entry lift (existing signal + novel precision filter) ===")
    print(liftdf.to_string(index=False))

    # ---------- (C) Exit discovery ----------
    pbt = CAP.load_panel_by_ticker()
    exit_sigs = ["char_break", "ext_z50>2", "ext_z200>2", "climax_churn", "stage3or4", "rs_accel<0", "trend<50"]
    # add boolean exit columns to each ticker frame
    for tk, g in pbt.items():
        g["ext_z50>2"] = (g["ext_z50"] > 2).astype(int)
        g["ext_z200>2"] = (g["ext_z200"] > 2).astype(int)
        g["stage3or4"] = g["stage"].isin([3, 4]).astype(int)
        g["rs_accel<0"] = (g["rs_accel"] < 0).astype(int)
        g["trend<50"] = (g["trend_score"] < 50).astype(int)
    exrows = []
    for s in exit_sigs:
        xc = CAP.exit_capture(pbt, w, s)
        if xc.empty:
            continue
        fired = xc[xc.fired == 1]
        exrows.append(dict(exit_signal=s, fire_rate=round(xc.fired.mean(), 3),
                           med_giveback=round(fired.giveback.median(), 3) if len(fired) else np.nan,
                           med_lag_days=round(fired.lag_days.median(), 1) if len(fired) else np.nan))
    exdf = pd.DataFrame(exrows).sort_values("med_giveback")
    exdf.to_csv("outputs/exit_scorecard.csv", index=False)
    print("\n=== (C) Exit discovery (giveback from peak; lower = sold nearer the top) ===")
    print(exdf.to_string(index=False))

    # archetype split of best exit
    for arch in ["Fast Cyclical Burst", "Multi-Year Compounder"]:
        wa = w[w.archetype == arch]
        rr = []
        for s in ["char_break", "stage3or4", "trend<50"]:
            xc = CAP.exit_capture(pbt, wa, s)
            fired = xc[xc.fired == 1] if not xc.empty else xc
            rr.append((s, round(fired.giveback.median(), 3) if len(fired) else np.nan,
                       round(fired.lag_days.median(), 1) if len(fired) else np.nan))
        print(f"  [{arch}] giveback/lag:", rr)


if __name__ == "__main__":
    main()
