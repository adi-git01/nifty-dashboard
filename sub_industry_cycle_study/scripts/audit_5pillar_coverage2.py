import os, pandas as pd, numpy as np

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE  # noqa: E402
from _paths import REPO  # noqa: E402
SUB_ALIAS = {
    "Telecom -  Equipment & Accessories": "Telecom - Equipment & Accessories",
    "Auto Components & Equipments": "Auto Components",
}
MFI_SYMBOLS = {
    "CREDITACC", "SPANDANA", "FUSION", "ARMANFIN", "SATIN", "MUTHOOTMF",
    "UJJIVANSFB", "UJJIVAN", "BANDHANBNK", "EQUITASBNK", "SURYODAY", "BHARATFIN",
}
DAIRY_SYMBOLS = {
    "HATSUN", "DODLA", "HERITGFOOD", "PARAGMILK", "VADILALIND", "UMANGDAIRY",
    "PRABHAT", "KWALITY",
}
NON_FERROUS_EXTRA = {"VEDL", "HINDZINC", "GRAVITA"}
DEFENSE_EXTRA = {"MAZDOCK", "SOLARINDS"}
SFB_EXCLUDE_FROM_BANKS = {"BANDHANBNK", "EQUITASBNK", "SURYODAY"}

def norm_t(s):
    return str(s).replace(".NS", "").replace(".BO", "").strip().upper()

px = pd.read_parquet(os.path.join(STORE, "pit_prices_2016_2026.parquet"),
                     columns=["date", "raw_symbol", "entity_id", "is_operating_equity", "med_turn_20d_cr"])
max_dt = px["date"].max()
last = px[(px["date"] == max_dt) & (px["is_operating_equity"] == True)].copy()
last["sym"] = last["raw_symbol"].map(norm_t)

tax = pd.read_parquet(os.path.join(STORE, "pit_taxonomy.parquet"))
print("Taxonomy cols:", list(tax.columns), "rows:", len(tax))
m = last.merge(tax[["entity_id", "sub_industry"]], on="entity_id", how="left")
m["sub_industry"] = m["sub_industry"].replace(SUB_ALIAS)

fa = pd.read_csv(os.path.join(REPO, "fundamentals_annual.csv"), usecols=["ticker"])
fq = pd.read_csv(os.path.join(REPO, "fundamentals_quarterly.csv"), usecols=["ticker"])
fa_e = pd.read_csv(os.path.join(REPO, "fundamentals_ext_annual.csv"), usecols=["ticker"])
fq_e = pd.read_csv(os.path.join(REPO, "fundamentals_ext_quarterly.csv"), usecols=["ticker"])
val = pd.read_csv(os.path.join(REPO, "valuation_snapshot.csv"), usecols=["ticker", "status"])
bs = pd.read_csv(os.path.join(REPO, "business_scores.csv"), usecols=["ticker"])

fa_n = {norm_t(x) for x in set(fa["ticker"]) | set(fa_e["ticker"])}
fq_n = {norm_t(x) for x in set(fq["ticker"]) | set(fq_e["ticker"])}
val_n = {norm_t(x) for x in set(val["ticker"])}
val_ok = {norm_t(x) for x in set(val[val["status"] == "OK"]["ticker"])}
bs_n = {norm_t(x) for x in set(bs["ticker"])}

liq = m[m["med_turn_20d_cr"] >= 2.0].copy()
print(f"\nOperating Equity Liquid (>=2 Cr): {len(liq)}")
print(f"  In FA    : {liq['sym'].isin(fa_n).sum()} ({liq['sym'].isin(fa_n).mean()*100:.1f}%)")
print(f"  In FQ    : {liq['sym'].isin(fq_n).sum()} ({liq['sym'].isin(fq_n).mean()*100:.1f}%)")
print(f"  In VAL   : {liq['sym'].isin(val_n).sum()} ({liq['sym'].isin(val_n).mean()*100:.1f}%)")
print(f"  In VAL_OK: {liq['sym'].isin(val_ok).sum()} ({liq['sym'].isin(val_ok).mean()*100:.1f}%)")
print(f"  In BS    : {liq['sym'].isin(bs_n).sum()} ({liq['sym'].isin(bs_n).mean()*100:.1f}%)")

miss_fq = liq[~liq["sym"].isin(fq_n)].sort_values("med_turn_20d_cr", ascending=False)
print(f"\nOperating equities missing from FQ ({len(miss_fq)}):")
print(miss_fq[["sym", "sub_industry", "med_turn_20d_cr"]].head(35).to_string(index=False))

# Check Target-8 coverage specifically
buckets = {}
for sub, grp in liq.groupby("sub_industry"):
    if pd.isna(sub):
        continue
    if sub == "Banks":
        buckets["Banks_Core"] = grp[~grp["sym"].isin(SFB_EXCLUDE_FROM_BANKS)]["sym"].tolist()
    else:
        buckets[sub] = grp["sym"].tolist()
buckets["MFI_Microfinance"] = liq[liq["sym"].isin(MFI_SYMBOLS)]["sym"].tolist()
buckets["Dairy_Products"] = liq[liq["sym"].isin(DAIRY_SYMBOLS)]["sym"].tolist()
buckets["Non_Ferrous_Expanded"] = sorted(set(buckets.get("Non - Ferrous Metals", [])) | set(liq[liq["sym"].isin(NON_FERROUS_EXTRA)]["sym"]))
buckets["Defense_Expanded"] = sorted(set(buckets.get("Aerospace & Defense", [])) | set(liq[liq["sym"].isin(DEFENSE_EXTRA)]["sym"]))

print("\nLow-coverage buckets (<80% FQ or <50% VAL_OK):")
for b, syms in sorted(buckets.items()):
    if not syms:
        continue
    c_fq = sum(s in fq_n for s in syms)
    c_vo = sum(s in val_ok for s in syms)
    if (c_fq / len(syms) < 0.85) or (c_vo / len(syms) < 0.50) or b in [
        "Banks_Core","MFI_Microfinance","Dairy_Products","Ferrous Metals",
        "Non_Ferrous_Expanded","Chemicals & Petrochemicals","Pharmaceuticals & Biotechnology","Defense_Expanded"
    ]:
        print(f"  {b:36s}: n={len(syms):3d} | FQ={c_fq:3d}/{len(syms):3d} ({c_fq/len(syms)*100:5.1f}%) | VAL_OK={c_vo:3d}/{len(syms):3d} ({c_vo/len(syms)*100:5.1f}%)")

# Test yfinance & external macro series
try:
    import yfinance as yf
    print("\nyfinance version:", yf.__version__)
except Exception as e:
    print("\nyfinance import error:", e)
