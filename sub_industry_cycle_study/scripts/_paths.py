"""OS-agnostic repo-relative path configuration for sub_industry_cycle_study scripts.

Override defaults via environment variables when pointing to an external PIT parquet store:
  - SUB_INDUSTRY_PIT_STORE : directory holding pit_prices_2016_2026.parquet & intermediate files
                             (defaults to sub_industry_cycle_study/results/)
  - NIFTY_REPO_ROOT        : root of nifty-dashboard repo (defaults to two levels above scripts/)
  - NSE11_RAW_DIR          : optional raw 11-year NSE bhavcopy archive for build_pit_prices.py
  - BACKFILL7_RAW_DIR      : optional 7-year backfill archive for build_pit_prices.py
"""
from __future__ import annotations

import os
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
RESULTS_DIR = STUDY_DIR / "results"
REPO_ROOT = Path(os.environ.get("NIFTY_REPO_ROOT", str(STUDY_DIR.parent)))
PIT_STORE_DIR = Path(os.environ.get("SUB_INDUSTRY_PIT_STORE", str(RESULTS_DIR)))
NSE11_RAW_DIR = Path(os.environ.get("NSE11_RAW_DIR", str(REPO_ROOT / "data" / "nse_raw_11y")))
BACKFILL7_RAW_DIR = Path(os.environ.get("BACKFILL7_RAW_DIR", str(REPO_ROOT / "data" / "nse_backfill_7y")))

# String aliases for legacy os.path.join(...) callers
STORE = str(PIT_STORE_DIR)
PIT_DIR = str(PIT_STORE_DIR)
OUT_DIR = str(PIT_STORE_DIR)
REPO = str(REPO_ROOT)
NSE11_ROOT = str(NSE11_RAW_DIR)
BACKFILL7_ROOT = str(BACKFILL7_RAW_DIR)


def resolve_replay_csv() -> str:
    """Prefer full pit_replay_2017_2026_v20_vs_v21.csv if present in PIT_STORE_DIR,
    else fall back to committed compact sector_monthly_panel_2017_2026_clean56.csv."""
    full = PIT_STORE_DIR / "pit_replay_2017_2026_v20_vs_v21.csv"
    if full.exists():
        return str(full)
    compact = RESULTS_DIR / "sector_monthly_panel_2017_2026_clean56.csv"
    if compact.exists():
        return str(compact)
    return str(full)
