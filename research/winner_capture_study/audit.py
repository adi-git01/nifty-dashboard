"""
Phase 3 — Audit existing dashboard parameters + asymmetric Entry!=Exit combo search.

Efficient design: precompute an entry-window eval frame (winner rows in [trough-pre,peak])
and a control eval frame (control rows in +/-window). Each carries all boolean "atoms"
plus capture_if_entry / lead_days. Any atom conjunction is then scored with groupby ops.
"""
import itertools
import numpy as np
import pandas as pd
import config as C

PRE = 21


def load():
    p = pd.read_parquet("data_cache/features_panel.parquet")
    p["date"] = pd.to_datetime(p["date"])
    w = pd.read_csv("outputs/winners.csv", parse_dates=["trough_date", "peak_date"])
    k = pd.read_csv("outputs/controls.csv", parse_dates=["event_date"])
    return p, w, k


# ---- atom definitions (causal booleans) ----
ENTRY_ATOMS = {
    "beaten_down(<-20%)":   lambda d: d["dist_52w"] < -20,
    "comp_rs>0":            lambda d: d["comp_rs"] > 0,
    "trend>=50":            lambda d: d["trend_score"] >= 50,
    "above_ma50":           lambda d: d["close"] > d["ma50"],
    "vol_score>=6":         lambda d: d["volume_score"] >= 6,
    "stage2":               lambda d: d["stage"] == 2,
    "rs_leads_price":       lambda d: d["rs_leads_price"] == 1,
    "pocket_pivot":         lambda d: d["pocket_pivot"] == 1,
    "base_compressed":      lambda d: d["bbw_rank"] < 0.25,
    "sector_thrust>10":     lambda d: d["sector_breadth_thrust"] > 10,
    "sector_leader":        lambda d: d["is_sector_leader"] == 1,
    "ud_vol_asym>1.2":      lambda d: d["ud_vol_asym"] > 1.2,
    "rs_accel>0":           lambda d: d["rs_accel"] > 0,
}
EXIT_ATOMS = {
    "char_break":           lambda d: d["char_break"] == 1,
    "ext_z50>2":            lambda d: d["ext_z50"] > 2,
    "ext_z200>2":           lambda d: d["ext_z200"] > 2,
    "climax_churn":         lambda d: d["climax_churn"] == 1,
    "trend<50":             lambda d: d["trend_score"] < 50,
    "below_ma50":           lambda d: d["close"] < d["ma50"],
    "stage3or4":            lambda d: d["stage"].isin([3, 4]),
    "rs_accel<0":           lambda d: d["rs_accel"] < 0,
}
# existing production signals, mapped to entry/exit
EXISTING_ENTRY = ["sig_patA", "sig_patB", "sig_rs_div", "sig_golden", "sig_ts_up", "sig_near_high"]
EXISTING_EXIT  = ["char_break", "climax_churn"]  # existing exits are weak; audited vs new


def build_eval_frames(p, w, k):
    pbt = {tk: g.sort_values("date") for tk, g in p.groupby("ticker", sort=False)}
    # entry eval: winner windows
    E = []
    for wi, row in w.iterrows():
        g = pbt.get(row["ticker"])
        if g is None:
            continue
        lo = row["trough_date"] - pd.Timedelta(days=PRE * 1.6)
        seg = g[(g["date"] >= lo) & (g["date"] <= row["peak_date"])].copy()
        if seg.empty:
            continue
        rng = row["peak_px"] - row["trough_px"]
        seg["win_id"] = wi
        seg["archetype"] = row["archetype"]
        seg["capture_if_entry"] = (row["peak_px"] - seg["close"]) / rng
        seg["lead_days"] = (seg["date"] - row["trough_date"]).dt.days * (5 / 7)
        E.append(seg)
    E = pd.concat(E, ignore_index=True)
    # control eval: +/- window around failed-move events
    Kc = []
    for ki, row in k.iterrows():
        g = pbt.get(row["ticker"])
        if g is None:
            continue
        e = row["event_date"]
        seg = g[(g["date"] >= e - pd.Timedelta(days=PRE * 1.6)) &
                (g["date"] <= e + pd.Timedelta(days=PRE * 1.6))].copy()
        if seg.empty:
            continue
        seg["ctrl_id"] = ki
        Kc.append(seg)
    Kc = pd.concat(Kc, ignore_index=True)
    return E, Kc, len(w)


def _entry_first(E, mask, n_win):
    """For each winner, first row where mask true -> capture & lead."""
    sub = E[mask]
    if sub.empty:
        return 0.0, np.nan, np.nan
    first = sub.sort_values("date").groupby("win_id").first()
    fire = len(first) / n_win
    return fire, first["capture_if_entry"].median(), first["lead_days"].median()


def _ctrl_fire(Kc, mask, n_ctrl):
    sub = Kc[mask]
    return sub["ctrl_id"].nunique() / n_ctrl if n_ctrl else np.nan


def main():
    p, w, k = load()
    E, Kc, n_win = build_eval_frames(p, w, k)
    n_ctrl = k.shape[0]
    print(f"[audit] entry-eval rows={len(E)} control-eval rows={len(Kc)} winners={n_win} controls={n_ctrl}")

    # precompute atom masks on both frames
    Eatom = {nm: fn(E) for nm, fn in {**ENTRY_ATOMS, **EXIT_ATOMS}.items()}
    Katom = {nm: fn(Kc) for nm, fn in {**ENTRY_ATOMS, **EXIT_ATOMS}.items()}
    for s in EXISTING_ENTRY:
        Eatom[s] = E[s] == 1; Katom[s] = Kc[s] == 1

    # ---------- univariate scorecard (existing + atoms), overall + by archetype ----------
    rows = []
    def score_entry(name, emask_all, emask_fast, emask_comp, kmask):
        fire, cap, lead = _entry_first(E, emask_all, n_win)
        fp = _ctrl_fire(Kc, kmask, n_ctrl)
        nf = (E["archetype"] == "Fast Cyclical Burst")
        nc = (E["archetype"] == "Multi-Year Compounder")
        fire_f, cap_f, lead_f = _entry_first(E[nf], emask_all[nf], (w.archetype == "Fast Cyclical Burst").sum())
        fire_c, cap_c, lead_c = _entry_first(E[nc], emask_all[nc], (w.archetype == "Multi-Year Compounder").sum())
        return dict(signal=name, kind="entry", fire_rate=round(fire, 3),
                    med_capture=round(cap, 3) if pd.notna(cap) else np.nan,
                    med_lead_days=round(lead, 1) if pd.notna(lead) else np.nan,
                    fp_rate=round(fp, 3), snr_lift=round(fire / fp, 2) if fp and fp > 0 else np.nan,
                    cap_cyclical=round(cap_f, 3) if pd.notna(cap_f) else np.nan,
                    cap_compounder=round(cap_c, 3) if pd.notna(cap_c) else np.nan)

    for name in EXISTING_ENTRY + list(ENTRY_ATOMS):
        rows.append(score_entry(name, Eatom[name], None, None, Katom[name]))
    sc = pd.DataFrame(rows).sort_values("med_capture", ascending=False)
    sc.to_csv("outputs/scorecard_entry.csv", index=False)

    # exit scorecard
    exrows = []
    for name in list(EXIT_ATOMS):
        em = Eatom[name]
        # exit timing: among winners, first fire AFTER peak measured via lead_days>0 proxy;
        # here we score how tightly the signal clusters near peak (median lead_days of fires in last 20% of move)
        fires = E[em]
        late = fires[fires["capture_if_entry"] < 0.2]   # near/after peak zone
        exrows.append(dict(signal=name, kind="exit",
                           fire_rate=round(len(fires) / max(len(E), 1), 3),
                           near_peak_frac=round(len(late) / max(len(fires), 1), 3)))
    pd.DataFrame(exrows).to_csv("outputs/scorecard_exit.csv", index=False)

    # ---------- asymmetric combo search ----------
    # ENTRY: 2- and 3-atom conjunctions, objective = med_capture * fire_rate / max(fp,0.05)
    combos = []
    names = list(ENTRY_ATOMS)
    for r in (2, 3):
        for combo in itertools.combinations(names, r):
            em = np.logical_and.reduce([Eatom[c].values for c in combo])
            fire, cap, lead = _entry_first(E, pd.Series(em, index=E.index), n_win)
            if fire < 0.10 or pd.isna(cap):
                continue
            km = np.logical_and.reduce([Katom[c].values for c in combo])
            fp = _ctrl_fire(Kc, pd.Series(km, index=Kc.index), n_ctrl)
            obj = cap * fire / max(fp, 0.05)
            combos.append(dict(combo=" & ".join(combo), n_atoms=r, fire_rate=round(fire, 3),
                               med_capture=round(cap, 3), med_lead_days=round(lead, 1),
                               fp_rate=round(fp, 3), snr_lift=round(fire / fp, 2) if fp > 0 else np.nan,
                               objective=round(obj, 3)))
    cdf = pd.DataFrame(combos).sort_values("objective", ascending=False)
    cdf.to_csv("outputs/combos_entry.csv", index=False)

    print("\n=== Existing entry signals (scorecard) ===")
    print(sc[sc.signal.str.startswith("sig_")].to_string(index=False))
    print("\n=== Top 10 entry atoms by median capture ===")
    print(sc[~sc.signal.str.startswith("sig_")].head(10).to_string(index=False))
    print("\n=== Top 12 asymmetric ENTRY combos ===")
    print(cdf.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
