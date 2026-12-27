"""Monthly V3-Cycle industry states and market throttle for enrich.py, from the repo's own sub-industry study."""
import os, sys, pandas as pd
os.chdir("/home/user/nifty-dashboard/sub_industry_cycle_study/scripts"); sys.path.insert(0, ".")
import backtest_v3_trinity_tournament_2017_2026 as T
OUT = "/tmp/valstudy/funnel/data"
sig, mkt = T.compute_trinity_signals(pd.read_csv("../results/sector_monthly_panel_2017_2026_clean56.csv", parse_dates=["date"]))
sig.to_parquet(f"{OUT}/industry_v3_monthly.parquet"); mkt.to_parquet(f"{OUT}/market_throttle_monthly.parquet")
