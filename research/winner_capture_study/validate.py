"""
Phase 5 — Anti-overfitting validation.
(1) Walk-forward: discover on troughs <= 2023-12-31 (IS), test on troughs >= 2024 (OOS).
(2) Sensitivity: perturb the recommended filter thresholds +/-15-20%; capture/fp must not collapse.
"""
import numpy as np
import pandas as pd
import config as C
import audit as A


def _subset_ids(w, k, lo=None, hi=None):
    wm = pd.Series(True, index=w.index)
    if lo is not None:
        wm &= (w["trough_date"] >= lo)
    if hi is not None:
        wm &= (w["trough_date"] <= hi)
    km = pd.Series(True, index=k.index)
    if lo is not None:
        km &= (k["event_date"] >= lo)
    if hi is not None:
        km &= (k["event_date"] <= hi)
    return set(w.index[wm]), set(k.index[km]), int(wm.sum()), int(km.sum())


def score(E, Kc, emask, kmask, win_ids, ctrl_ids, n_win, n_ctrl):
    es = E[emask & E["win_id"].isin(win_ids)]
    fire = es["win_id"].nunique() / n_win if n_win else np.nan
    cap = es.sort_values("date").groupby("win_id")["capture_if_entry"].first().median() if not es.empty else np.nan
    ks = Kc[kmask & Kc["ctrl_id"].isin(ctrl_ids)]
    fp = ks["ctrl_id"].nunique() / n_ctrl if n_ctrl else np.nan
    return fire, cap, fp


def main():
    p, w, k = A.load()
    E, Kc, _ = A.build_eval_frames(p, w, k)

    # recommended entry rules (existing signal + novel confirmation filter)
    rules = {
        "patB (baseline)":        (E["sig_patB"] == 1,                                    Kc["sig_patB"] == 1),
        "patB + comp_rs>0":       ((E["sig_patB"] == 1) & (E["comp_rs"] > 0),             (Kc["sig_patB"] == 1) & (Kc["comp_rs"] > 0)),
        "patB + base_compressed": ((E["sig_patB"] == 1) & (E["bbw_rank"] < 0.25),         (Kc["sig_patB"] == 1) & (Kc["bbw_rank"] < 0.25)),
        "patA + comp_rs>0":       ((E["sig_patA"] == 1) & (E["comp_rs"] > 0),             (Kc["sig_patA"] == 1) & (Kc["comp_rs"] > 0)),
        "patA + base_compressed": ((E["sig_patA"] == 1) & (E["bbw_rank"] < 0.25),         (Kc["sig_patA"] == 1) & (Kc["bbw_rank"] < 0.25)),
    }

    is_w, is_k, nW_is, nK_is = _subset_ids(w, k, hi=pd.Timestamp(C.IS_END))
    oos_w, oos_k, nW_oos, nK_oos = _subset_ids(w, k, lo=pd.Timestamp(C.OOS_START))
    print(f"[walk-forward] IS winners={nW_is} controls={nK_is} | OOS winners={nW_oos} controls={nK_oos}")

    rows = []
    for name, (em, km) in rules.items():
        f_i, c_i, fp_i = score(E, Kc, em, km, is_w, is_k, nW_is, nK_is)
        f_o, c_o, fp_o = score(E, Kc, em, km, oos_w, oos_k, nW_oos, nK_oos)
        rows.append(dict(rule=name,
                         IS_fire=round(f_i, 3), IS_cap=round(c_i, 3), IS_fp=round(fp_i, 3),
                         IS_snr=round(f_i / fp_i, 2) if fp_i and fp_i > 0 else np.nan,
                         OOS_fire=round(f_o, 3), OOS_cap=round(c_o, 3), OOS_fp=round(fp_o, 3),
                         OOS_snr=round(f_o / fp_o, 2) if fp_o and fp_o > 0 else np.nan))
    wf = pd.DataFrame(rows)
    wf.to_csv("outputs/walkforward.csv", index=False)
    print("\n=== Walk-forward (IS <=2023 discover / OOS >=2024 test) ===")
    print(wf.to_string(index=False))

    # ---------- sensitivity: perturb the recommended filter thresholds ----------
    allw, allk = set(w.index), set(k.index)
    nW, nK = len(w), len(k)
    sens = []
    for cr in [-3, -1.5, 0, 1.5, 3]:                       # comp_rs threshold
        em = (E["sig_patB"] == 1) & (E["comp_rs"] > cr)
        km = (Kc["sig_patB"] == 1) & (Kc["comp_rs"] > cr)
        f, c, fp = score(E, Kc, em, km, allw, allk, nW, nK)
        sens.append(dict(param="patB+comp_rs>θ", theta=cr, fire=round(f, 3), cap=round(c, 3),
                         fp=round(fp, 3), snr=round(f / fp, 2) if fp > 0 else np.nan))
    for bb in [0.20, 0.225, 0.25, 0.275, 0.30]:            # base_compressed bbw_rank threshold
        em = (E["sig_patB"] == 1) & (E["bbw_rank"] < bb)
        km = (Kc["sig_patB"] == 1) & (Kc["bbw_rank"] < bb)
        f, c, fp = score(E, Kc, em, km, allw, allk, nW, nK)
        sens.append(dict(param="patB+bbw_rank<θ", theta=bb, fire=round(f, 3), cap=round(c, 3),
                         fp=round(fp, 3), snr=round(f / fp, 2) if fp > 0 else np.nan))
    sdf = pd.DataFrame(sens)
    sdf.to_csv("outputs/sensitivity.csv", index=False)
    print("\n=== Sensitivity (+/-15-20% threshold perturbation) ===")
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
