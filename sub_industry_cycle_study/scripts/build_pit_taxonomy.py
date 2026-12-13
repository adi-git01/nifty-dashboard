"""Step 2 (Option B Phase 0): Build Audited PIT Industry Taxonomy Parquet.

Maps all operating equities in pit_prices_2016_2026.parquet across 5 explicit layers:
  1. SUB_INDUSTRY_MAP (canonical 59 NSE sub-industries, 1,713 symbols)
  2. data/industry_extra.csv (766 symbols, normalized to canonical labels where obvious)
  3. symbol_changes.csv (rename/entity_id propagation)
  4. Historical Delisted / Merged Liquid Audit (all 72 disappeared >=2Cr/d stocks 2016-2025)
  5. Remaining unmapped operating equities tagged 'Unclassified (Historical)' — NEVER dropped!
"""
from __future__ import annotations

import os
import sys
from typing import Dict

import pandas as pd

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import REPO_ROOT  # noqa: E402
from _paths import PIT_DIR  # noqa: E402
sys.path.insert(0, REPO_ROOT)

DELISTED_HISTORICAL_MAP: Dict[str, str] = {
    # Finance / NBFC / Housing / Capital Markets
    "HDFC": "Finance",
    "BHARATFIN": "Finance",
    "SKSMICRO": "Finance",
    "DHFL": "Finance",
    "RELCAPITAL": "Finance",
    "PEL": "Finance",
    "UJJIVAN": "Finance",
    "IDFC": "Finance",
    "CAPF": "Finance",
    "EQUITAS": "Finance",
    "IBVENTURES": "Finance",
    "DHANI": "Finance",
    "GRUH": "Finance",
    "SHRIRAMCIT": "Finance",
    "SREINFRA": "Finance",
    "ABIRLANUVO": "Finance",
    "ISEC": "Capital Markets",
    # Banks
    "ORIENTBANK": "Banks",
    "ALBK": "Banks",
    "SYNDIBANK": "Banks",
    "ANDHRABANK": "Banks",
    "LAKSHVILAS": "Banks",
    "VIJAYABANK": "Banks",
    # IT - Software
    "MINDTREE": "IT - Software",
    "HEXAWARE": "IT - Software",
    "GEOMETRIC": "IT - Software",
    "8KMILES": "IT - Software",
    "CIGNITITEC": "IT - Software",
    "JUMPNET": "IT - Software",
    # Ferrous Metals
    "TATASPONGE": "Ferrous Metals",
    "TINPLATE": "Ferrous Metals",
    "TATAMETALI": "Ferrous Metals",
    "TATASTLBSL": "Ferrous Metals",
    "JSLHISAR": "Ferrous Metals",
    "JSWISPL": "Ferrous Metals",
    "TATASTLLP": "Ferrous Metals",
    "BHUSANSTL": "Ferrous Metals",
    # Automobiles & Auto Components
    "TATAMTRDVR": "Automobiles",
    "PRICOL": "Auto Components",
    "AMTEKAUTO": "Auto Components",
    "WABCOINDIA": "Auto Components",
    "TUBEINVEST": "Auto Components",
    # Oil & Gas / Petroleum
    "CAIRN": "Oil",
    "ESSAROIL": "Petroleum Products",
    # Consumer / Retailing / Food / Beverages / Entertainment / Media / Textiles
    "FRETAIL": "Retailing",
    "FRL": "Retailing",
    "FCONSUMER": "Food Products",
    "FCEL": "Food Products",
    "GSKCONS": "Food Products",
    "KWALITY": "Food Products",
    "TATACOFFEE": "Beverages",
    "MANPASAND": "Beverages",
    "UPERGANGES": "Agricultural Food & other Products",
    "OUDHSUG": "Agricultural Food & other Products",
    "BURGERKING": "Leisure Services",
    "INOXLEISUR": "Entertainment",
    "TV18BRDCST": "Media",
    "AIFL": "Textiles & Apparels",
    "SINTEX": "Textiles & Apparels",
    # Cement / Construction / Industrial / Chemicals / Pharma / Transport / Durables
    "DALMIABHA": "Cement & Cement Products",
    "SANGHIIND": "Cement & Cement Products",
    "JPASSOCIAT": "Construction",
    "PIPAVAVDOC": "Aerospace & Defense",
    "RDEL": "Aerospace & Defense",
    "LLOYDELENG": "Consumer Durables",
    "BHARATIWIN": "Electrical Equipment",
    "PHILIPCARB": "Chemicals & Petrochemicals",
    "MEGH": "Chemicals & Petrochemicals",
    "DISHMAN": "Pharmaceuticals & Biotechnology",
    "SPICEJET": "Transport Services",
    "GATI": "Transport Services",
    "ACLGATI": "Transport Services",
}


def main() -> None:
    from utils.nifty1000_list import SUB_INDUSTRY_MAP

    px_path = os.path.join(PIT_DIR, "pit_prices_2016_2026.parquet")
    px = pd.read_parquet(px_path, columns=["raw_symbol", "entity_id", "is_operating_equity"])
    op = px[px["is_operating_equity"]].drop_duplicates(["raw_symbol", "entity_id"]).copy()

    # Build symbol -> (sub_industry, source)
    sym_map: Dict[str, tuple[str, str]] = {}
    for k, v in SUB_INDUSTRY_MAP.items():
        s = k.replace(".NS", "").upper().strip()
        sym_map[s] = (str(v).strip(), "nifty1000_list_2026")

    extra_path = os.path.join(REPO_ROOT, "data/industry_extra.csv")
    if os.path.exists(extra_path):
        ex = pd.read_csv(extra_path)
        for r in ex.itertuples():
            s = str(r.ticker).replace(".NS", "").upper().strip()
            if s not in sym_map and pd.notna(r.industry) and str(r.industry).strip():
                sym_map[s] = (str(r.industry).strip(), "industry_extra_csv")

    # Propagate across symbol_changes (both old->new and new->old)
    sc_path = os.path.join(REPO_ROOT, "data/nse/symbol_changes.csv")
    if os.path.exists(sc_path):
        sc = pd.read_csv(sc_path)
        for _ in range(4):
            for r in sc.itertuples():
                o = str(r.old).strip().upper()
                n = str(r.new).strip().upper()
                if o not in sym_map and n in sym_map:
                    sym_map[o] = (sym_map[n][0], f"{sym_map[n][1]}+rename")
                elif n not in sym_map and o in sym_map:
                    sym_map[n] = (sym_map[o][0], f"{sym_map[o][1]}+rename")

    # Historical delisted/merged explicit audit layer
    for s, ind in DELISTED_HISTORICAL_MAP.items():
        if s not in sym_map:
            sym_map[s] = (ind, "historical_delisted_audit")
            # Propagate if delisted entity also stitched
            ent_hit = op.loc[op["raw_symbol"] == s, "entity_id"]
            for ent in ent_hit.unique():
                if ent not in sym_map:
                    sym_map[ent] = (ind, "historical_delisted_audit+rename")

    # Resolve per entity_id (prefer entity_id match, else any raw_symbol match for that entity)
    ent_rows = op.groupby("entity_id")["raw_symbol"].apply(list).to_dict()
    records = []
    for ent, raws in sorted(ent_rows.items()):
        hit = sym_map.get(ent)
        if hit is None:
            for rs in raws:
                if rs in sym_map:
                    hit = sym_map[rs]
                    break
        if hit is None:
            hit = ("Unclassified (Historical)", "unclassified")
        records.append({
            "entity_id": ent,
            "raw_symbols": "|".join(sorted(set(raws))),
            "sub_industry": hit[0],
            "source": hit[1],
        })

    tax_df = pd.DataFrame(records)
    out_path = os.path.join(PIT_DIR, "pit_taxonomy.parquet")
    tax_df.to_parquet(out_path, index=False)
    print(f"Wrote {out_path}: {len(tax_df):,} operating entities | {tax_df['sub_industry'].nunique()} sub-industries")
    print("Source breakdown:", tax_df["source"].value_counts().to_dict())


if __name__ == "__main__":
    main()
