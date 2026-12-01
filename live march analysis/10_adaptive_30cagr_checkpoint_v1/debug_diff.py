import sys, re
sys.path.insert(0, r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\adaptive_30cagr")
import run_flagship_and_adversarial_audit as rf
import numpy as np, pandas as pd

F = rf.load_panel()
U_clean = rf.clean_etf_mask(F)
F["U_2cr"] = U_clean
z_ind, grp_hot, rt, rm = rf.build_industry_rs_hybrid(F)
reg = rf.compute_regime_series(F, rt, rm)
print("crash_now days:", int((reg["P_stress"] > 0.65).sum()), "thrust_now days:", int((reg["E_floor"] >= 0.78).sum()))

# Compare E_regime vs E_raw
E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
print("Diff E_raw vs reg['E_raw']:", np.nanmax(np.abs(E_raw - reg["E_raw"])))

score = np.where(
    U_clean & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"]),
    0.45 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.30 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.15 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0), 0.0)
    + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0),
    np.nan,
)

# Print exact trades in 2016-2017 by running run_flagship on 2016-04-01..2018-01-31
r1 = rf.run_flagship(F, U_clean, score, grp_hot, reg, n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0,
                     pyramid_add=0.0, use_regime="continuous", def_mode="gold_tbill",
                     start_date="2016-04-01", end_date="2018-01-31")
print("rf 2016-17:", r1["full"], "n_closed:", r1["n_closed"], "uc/lc:", r1["uc_blocks"], r1["lc_deferrals"])
print("Worst 2016-17 stocks:", [(s, round(v/1e5, 2)) for s, v in sorted(r1["stock_pnl_all"].items(), key=lambda kv: kv[1])[:8]])
print("Best  2016-17 stocks:", [(s, round(v/1e5, 2)) for s, v in sorted(r1["stock_pnl_all"].items(), key=lambda kv: -kv[1])[:8]])

# Now test with start_date="2016-04-01" vs what run_pure_signal_lab had!
# WAIT: check t_start in run_pure_signal_lab vs run_flagship!
dates = F["dates"]
ts1 = int(np.searchsorted(dates, pd.Timestamp("2016-04-01")))
ts2 = max(ts1, 253)
print("t_start pure:", ts1, dates[ts1], "| t_start flagship:", ts2, dates[ts2])
