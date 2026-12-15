"""
Central config for the Winner Capture Study.
Self-contained research workspace — imports nothing from production code.
"""
import os

ROOT       = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(ROOT, "..", ".."))
DATA_CACHE = os.path.join(ROOT, "data_cache")
OUTPUTS    = os.path.join(ROOT, "outputs")
for _d in (DATA_CACHE, OUTPUTS):
    os.makedirs(_d, exist_ok=True)

# --- Universe ---
UNIVERSE_CSV = os.path.join(REPO_ROOT, "data", "nifty1000_list.csv")

# Famous-cycle names injected explicitly so the study is not survivorship-blind
# to the canonical Indian cyclical archetypes (added if present in yfinance).
CYCLE_SEEDS = {
    "Specialty Chemicals": ["DEEPAKNTR.NS","AARTIIND.NS","NAVINFLUOR.NS","VINATIORGA.NS","ALKYLAMINE.NS","BALAMINES.NS","FINEORG.NS","CLEAN.NS","TATACHEM.NS"],
    "Sugar":               ["BALRAMCHIN.NS","TRIVENI.NS","DHAMPURSUG.NS","DALMIASUG.NS","BAJAJHIND.NS","RENUKA.NS","DCMSHRIRAM.NS"],
    "PSU/SFB Banks":       ["SBIN.NS","BANKBARODA.NS","PNB.NS","CANBK.NS","UNIONBANK.NS","IOB.NS","UCOBANK.NS","MAHABANK.NS","J&KBANK.NS","EQUITASBNK.NS","UJJIVANSFB.NS"],
    "Gold Loan / NBFC":    ["MUTHOOTFIN.NS","MANAPPURAM.NS","CHOLAFIN.NS","BAJFINANCE.NS","SHRIRAMFIN.NS","LICHSGFIN.NS"],
    "Metals / Commodities":["HINDALCO.NS","JINDALSTEL.NS","NATIONALUM.NS","SAIL.NS","VEDL.NS","HINDZINC.NS","JSWSTEEL.NS","TATASTEEL.NS","APLAPOLLO.NS"],
    "Energy / Oil":        ["OIL.NS","ONGC.NS","GAIL.NS","IGL.NS","MGL.NS","GUJGASLTD.NS","AEGISLOG.NS"],
    "Defence / Capex":     ["HAL.NS","BEL.NS","BDL.NS","MAZDOCK.NS","COCHINSHIP.NS","DATAPATTNS.NS","ZENTEC.NS","PARAS.NS","BHEL.NS","GRSE.NS"],
    "Compounders":         ["RELIANCE.NS","TITAN.NS","PIIND.NS","APLLTD.NS","PERSISTENT.NS","POLYCAB.NS","DIXON.NS","KEI.NS","SUPREMEIND.NS","ASTRAL.NS","ABB.NS","SIEMENS.NS","CGPOWER.NS"],
}

# --- Date window ---
# Start early enough to give a 1y lookback at the 2020 COVID trough.
START_DATE = "2018-06-01"
END_DATE   = "2026-12-12"

# --- Winner definition ---
WINNER_MIN_GAIN   = 1.00     # >= 100% trough-to-peak
WINNER_MIN_MONTHS = 3        # move must span >= 3 months
WINNER_MAX_MONTHS = 36       # ... and <= 36 months
MIN_MEDIAN_TURNOVER_CR = 1.0 # >= Rs 1 cr median daily turnover in the base (liquidity floor)
FAST_BURST_MONTHS = 9        # <= 9 months trough->peak => "Fast Cyclical Burst", else "Multi-Year Compounder"

# --- Control (failed move) definition ---
CONTROL_MIN_POP   = 0.20     # rallied >= 20% off a local low ...
CONTROL_MAX_POP   = 0.40     # ... up to 40%
CONTROL_FAIL_GIVEBACK = 0.80 # ... then gave back >= 80% of that pop (round-trip / failed move)

# --- Oracle exit ---
EXIT_DRAWDOWN = 0.30         # cycle peak = last high before a >= 30% decline

# --- Walk-forward split ---
IS_END   = "2023-12-31"      # in-sample discovery window end
OOS_START = "2024-01-01"     # out-of-sample test window start
