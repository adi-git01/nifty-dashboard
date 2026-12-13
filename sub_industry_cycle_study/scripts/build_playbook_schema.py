"""Build structured JSON schema covering the 8 deep specialist desks + all 63 NSE sub-industries."""
from __future__ import annotations

import json
import os
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import PIT_DIR  # noqa: E402
DESK_8_SUMMARIES = {
    "Banks_Core": {
        "kpis": ["SCB Credit vs Deposit Growth & System CD Ratio (RBI Fortnightly)", "System GNPA & Credit Cost (RBI FSR)", "Repo/CRR Stance & System NIM (RBI MPC)"],
        "entry_trigger": "SCB Credit >=15% YoY & Deposits >=14% (or GNPA inflecting down w/ CD <78%) + breadth_200 >=60%, breadth_50 >=65%, dist_dma200 >3%, rs_126d >0%",
        "exit_trigger": "SCB GNPA <2.0% & Credit Cost <0.45% floor with CD >82% and NIM rolling over <=3.1% + breadth_50 <45% or dist_dma200 <0%",
        "live_action": "ENTER / SELECTIVE RIDE (NIM & Asset-Quality Turnarounds + Deposit Compounders)",
        "top_names": ["PNB", "SOUTHBANK", "ESAFSFB", "MAHABANK", "UNIONBANK", "KOTAKBANK", "ICICIBANK"],
        "avoid_names": ["YESBANK", "AUBANK", "INDUSINDBK"],
        "key_falsifier": "CD ratio >84% forcing renewed deposit war OR system credit cost >0.65% OR breadth_50 <50%",
    },
    "MFI_Microfinance": {
        "kpis": ["Industry PAR 31-90 / PAR 31-180 & X-Bucket CE (MFIN Micrometer)", "GLP QoQ/YoY Growth & Guardrails 2.0 Compliance (MFIN)", "Bank Funding Lines & NIM/Yield Spread (RBI/Results)"],
        "entry_trigger": "PAR 31-90 <=1.0% & sequential GLP QoQ >0% & Guardrails >90% + breadth_200 >=40-50%, dist_dma200 >0%, rs_63d >0%",
        "exit_trigger": "GLP >25-30% YoY overheating or defensive yield cuts >=50 bps + breadth_200 <40% & dist_dma200 <0% & rs_63d <-5%",
        "live_action": "AVOID / WAIT ON WATCHLIST (Fundamentals inflected, tape in -20.1% 3M bleed; do NOT catch knife early)",
        "top_names": ["SATIN", "UJJIVANSFB", "ARMANFIN", "CREDITACC"],
        "avoid_names": ["SPANDANA", "FUSION", "EQUITASBNK"],
        "key_falsifier": "Trigger to upgrade: breadth_200 crosses >=40% with UJJIVANSFB, ARMANFIN & CREDITACC reclaiming 200-DMA & H2 NIM stabilizing",
    },
    "Dairy_Products": {
        "kpis": ["Domestic SMP Rs/kg & Global GDT SMP USD/MT (NCDFI/CLAL)", "Flush vs Lean Raw Milk Procurement & Feed Cost (State Co-ops)", "VAP Mix % & Consolidated EBITDA Margin"],
        "entry_trigger": "Domestic SMP >Rs 245-260/kg + retail price pass-through catching peaking flush procurement + breadth_200 >=60-80% & rs_126d >0%",
        "exit_trigger": "SMP glut <=Rs 220-230/kg OR lean procurement shock compressing EBITDA >200 bps YoY + breadth_200 <50% & rs_63d <-5%",
        "live_action": "OVERWEIGHT / ACCUMULATE PULLBACKS (H2 FY27 margin recovery + GDT >$4,160/MT export parity)",
        "top_names": ["PARAGMILK", "VADILALIND", "HATSUN"],
        "avoid_names": ["DODLA (watch until 200DMA reclaim)", "HERITGFOOD (wait margin >6.5%)"],
        "key_falsifier": "Dec 2026-Feb 2027 flush fails to cool TN/MH/AP milk prices OR breadth_200 breaks <50%",
    },
    "Ferrous Metals": {
        "kpis": ["Raw-Material Spread (HRC - 0.85*HCC - 1.6*IronOre)", "Mill EBITDA/tonne vs Trough/Normalized", "China FOB HRC & BF Utilization + DGTR Safeguard Duty"],
        "entry_trigger": "HRC-RM spread expanding WoW (HCC <$200/t or demand-led HRC restocking) + breadth_200 >50%, dist_dma200 >0%, 2+ of top-4 primaries >200DMA",
        "exit_trigger": "HCC >$220-250/t squeezing flat HRC OR China HRC <$500/t dumping OR GoI export duty + dist_dma200 <0% & breadth_200 <40%",
        "live_action": "AVOID BROAD PRIMARIES / HOLD DECOUPLED BACKLOG LONGS ONLY",
        "top_names": ["WELCORP", "SHYAMMETL", "JSWSTEEL (watchlist)"],
        "avoid_names": ["TATASTEEL", "SAIL", "GPIL", "APLAPOLLO"],
        "key_falsifier": "Bullish flip needs HCC <$200/t or China HRC >$515/t + breadth_200 >50%; bearish worsening if 11.5% safeguard diluted",
    },
    "Non_Ferrous_Expanded": {
        "kpis": ["LME Al/Zn/Cu vs 90th-pct Cost Curve & Ex-China Stocks", "Alumina-to-Aluminium Ratio & Copper/Zinc Spot TCs", "DXY & Fed/China Industrial Stimulus Impulse"],
        "entry_trigger": "LME Al >$2,650/t (90th pct floor) with <2.5wk stocks + DXY <101 + breadth_200 >=50% off washout <=25% & rs_63d >0%",
        "exit_trigger": "Wave-5 Stage2 ends with breadth_200 <40%, rs_63d <-5%, 4+ of top-6 majors <200DMA OR LME stocks rebuilding >3.5wk on DXY >103",
        "live_action": "REDUCE / TRIM / UNDERWEIGHT (Wave 5 terminated 2026-11-25; all 6 liquid majors below 200DMA)",
        "top_names": ["HINDZINC", "HINDALCO", "GRAVITA (defensive/relative holds only)"],
        "avoid_names": ["HINDCOPPER", "NATIONALUM", "VEDL"],
        "key_falsifier": "Upgrade if HINDZINC/HINDALCO/GRAVITA lift breadth_200 >=50% & DXY falls <101",
    },
    "Chemicals & Petrochemicals": {
        "kpis": ["China Chemical Export Price Pressure & Soda Ash/Naphtha Spreads", "DGTR Anti-Dumping / Safeguard Duty Calendar (R-134a, HFC, Soda Ash, Phenol)", "Global Agrochem Inventory Days & Plant Utilization"],
        "entry_trigger": "breadth_200 >45-50% off <20% trough ONLY inside ADD-protected Fluorochem / CDMO / Battery Tech with RS_6m >+15% & dist_dma200 >+10%",
        "exit_trigger": "Bulk commodities w/o ADD (AVOID) OR leader close <200DMA / margin -300 bps YoY / sector breadth_200 <40%",
        "live_action": "SELECTIVE BUY MOAT LEADERS ONLY — AVOID COMMODITY BETA",
        "top_names": ["NAVINFLUOR", "ACUTAAS", "AETHER", "NEOGEN", "FLUOROCHEM", "GRWRHITECH"],
        "avoid_names": ["TATACHEM", "DEEPAKNTR", "AARTIIND", "SRF", "HSCL"],
        "key_falsifier": "Crude >$92/bbl squeeze, China export price leg-down into CDMOs, OR breadth_200 <40%",
    },
    "Pharmaceuticals & Biotechnology": {
        "kpis": ["US Generic Price Erosion % & ASHP Active Drug Shortages", "BIOSECURE/GLP-1 CDMO RFPs & CWIP-to-Asset-Turn Inflection", "China KSM Price Deflation + USFDA OAI/VAI Resolution + Pharmarack Chronic MAT"],
        "entry_trigger": "CDMO asset turn rising >=1.0x + Biosecure/peptide commercial ramp (DO NOT exit chronic compounders on sector breadth dips)",
        "exit_trigger": "9-12m prior to single-molecule LOE cliffs (e.g., gRevlimid Jan 2026) OR USFDA OAI/Import Alert escalation OR CDMO RFP stall + stock <200DMA",
        "live_action": "OVERWEIGHT / ROTATE INTO CDMO, PEPTIDES & CHRONIC LEADERS",
        "top_names": ["LAURUSLABS", "DIVISLAB", "SAILIFE", "GLAND", "PPLPHARMA", "NEULANDLAB", "TORNTPHARM"],
        "avoid_names": ["BIOCON", "LUPIN", "ALKEM", "CIPLA (post-gRevlimid US drag)"],
        "key_falsifier": "US Section 232 tariff escalation without grace exemption, FDA OAI wave, OR China KSM/solvent spike",
    },
    "Defense_Expanded": {
        "kpis": ["MoD Capital Outlay YoY Growth & Domestic Procurement Earmark", "DAC AoN Cumulative Pipeline & Export Growth", "Order Book / TTM Revenue & GE F404 Physical Engine Delivery Cadence"],
        "entry_trigger": "Prior 180d min_b200 <=25%, breadth_200 reclaims >50%, breadth_50 >60%, MoD capex growth >=12% YoY, RS_126d >0%",
        "exit_trigger": "Index P/E >=70x OR capex YoY drops <8% / OEM delivery slippages OR breadth_50 <50% & breadth_200 <60% divergence",
        "live_action": "OVERWEIGHT / ACCUMULATE LIQUID ELECTRONICS & ENGINE-RAMP COMPOUNDERS",
        "top_names": ["HAL", "DATAPATTNS", "SOLARINDS", "BEL", "UNIMECH (pullbacks)", "CYIENTDLM (pullbacks)"],
        "avoid_names": ["COCHINSHIP", "MAZDOCK", "GRSE", "BDL (below 200DMA)"],
        "key_falsifier": "GE F404 batch/Tejas Mk1A Q4 FY27 delivery delays, FY28 budget capex <+10% YoY, OR breadth_200 <55%",
    },
}

FAMILY_TEMPLATES = {
    "Credit & Financial Cycles": {
        "sub_industries": ["Banks_Core", "MFI_Microfinance", "Finance", "Capital Markets", "Insurance", "Financial Technology (Fintech)"],
        "leading_kpis": ["RBI Credit/Deposit Ratio & Net Interest Margin", "PAR-30/GNPA & Credit Cost Inflection", "MFs/Demat/ADTO Capital-Market Turnover & IRDAI Combined Ratio"],
        "primary_sources": "RBI Fortnightly/FSR, MFIN Micrometer, NSE/AMFI/CDSL Monthly Flows",
        "cycle_rule": "Dual Credit-Cycle + breadth_200 >= 50% (never catch PAR-30 knives below 200DMA)",
    },
    "Commodity & Raw-Material Cyclicals": {
        "sub_industries": ["Ferrous Metals", "Non_Ferrous_Expanded", "Non - Ferrous Metals", "Diversified Metals", "Minerals & Mining", "Metals & Minerals Trading", "Consumable Fuels", "Oil", "Gas", "Petroleum Products"],
        "leading_kpis": ["Spot Product vs Input Spread (HRC-HCC, Alumina/LME Al, GRM/Crack, Brent)", "Exchange/Dealer Inventories (LME+SHFE Weeks, Mill Stock)", "DGTR Anti-Dumping / Safeguard Duties & China Capacity Utilization"],
        "primary_sources": "LME/SHFE, BigMint/SteelMint, DGTR/Customs, PPAC/Brent",
        "cycle_rule": "Classic boom-bust Stage-2 entry -> Stage-4 exit to T-Bills (cut 60-70% B&H drawdowns)",
    },
    "Chemicals, Agri & Materials Processing": {
        "sub_industries": ["Chemicals & Petrochemicals", "Fertilizers & Agrochemicals", "Paper, Forest & Jute Products", "Cement & Cement Products", "Other Construction Materials", "Textiles & Apparels"],
        "leading_kpis": ["China Export Price/Dumping Index & Landed Parity", "Channel Destocking Days & Plant Utilization %", "Input-Output Spread (Cotton-Yarn, Pulp, Clinker-Fuel/PetCoke, Subsidy)"],
        "primary_sources": "DGTR Trade Remedies, China Customs / ICIS / PPAC, Department of Fertilizers",
        "cycle_rule": "Sub-segment differentiated: trade-remedy/moat leaders only; avoid broad index chases in oversupply",
    },
    "Capex, Infrastructure, Defense & Industrials": {
        "sub_industries": ["Defense_Expanded", "Aerospace & Defense", "Electrical Equipment", "Industrial Manufacturing", "Industrial Products", "Construction", "Power", "Engineering Services", "Other Utilities", "Commercial Services & Supplies"],
        "leading_kpis": ["Union/State Capex & MoD AoN / T&D CEA Tender Pipeline", "Book-to-Bill (OB/TTM Rev) & Working Capital / DSO Days", "T&D Transformer/Power Peak Deficit & Capacity Utilization"],
        "primary_sources": "MoD/DAC, CEA/POSOCO, Controller General of Accounts Capex, BSE/NSE Order Wins",
        "cycle_rule": "Long-duration Stage-2 trend follow, trimmed strictly at valuation blow-offs (>=60-70x) + breadth_50 <50%",
    },
    "Autos, Mobility & Transport": {
        "sub_industries": ["Automobiles", "Auto Components", "Agricultural, Commercial & Construction Vehicles", "Transport Services", "Transport Infrastructure"],
        "leading_kpis": ["FADA Retail Registrations & Dealer Inventory Days", "EV/CV Freight Rates, Toll/Port/Cargo Container TEU Volumes", "Steel/Al/Rubber RM Basket Lag (1-2Q)"],
        "primary_sources": "FADA/Vahan, SIAM, Baltic/WCI Freight Index, IPA Port Traffic, NHAI Toll",
        "cycle_rule": "Enter post dealer-destocking + Stage-2 breadth thrust; exit when retail < wholesale inventory spikes",
    },
    "Pharma, Healthcare & Tech Exports": {
        "sub_industries": ["Pharmaceuticals & Biotechnology", "Healthcare Services", "Healthcare Equipment & Supplies", "IT - Services", "IT - Software", "IT - Hardware"],
        "leading_kpis": ["USFDA OAI/VAI & Biosecure CDMO CWIP-Turn", "Hospital ARPOB & Occupancy % (Healthcare Services)", "US BFSI/Discretionary ACV Book-to-Bill, GenAI Deal TCV & Attrition (IT)"],
        "primary_sources": "USFDA Inspection Dashboard, ASHP Shortages, ISG/Gartner/Company TCV, Pharmarack",
        "cycle_rule": "Sub-engine rotation (DO NOT whipsaw secular chronic/hospital compounders; trend-time US generics & IT discretionary)",
    },
    "Real Estate & Consumer Discretionary": {
        "sub_industries": ["Realty", "Consumer Durables", "Retailing", "Leisure Services", "Entertainment", "Media", "Printing & Publication", "Other Consumer Services"],
        "leading_kpis": ["Unsold Housing Months of Inventory & Pre-Sales / Launches (Realty)", "Cooling-Degree Days / Channel Inventory / SSSG (Durables & Retail)", "Hotel RevPAR / Occupancy & Multiplex ATP/Footfalls"],
        "primary_sources": "Liases Foras/PropEquity, IMD Weather/RERA Filings, Quarterly SSSG & RevPAR",
        "cycle_rule": "Pre-sales/inventory absorption leads P&L by 4-8Q in Realty; Stage-2 breadth works cleanly on discretionary swings",
    },
    "Dairy, Staples, Telecom & Diversified": {
        "sub_industries": ["Dairy_Products", "Food Products", "Agricultural Food & other Products", "Beverages", "Diversified FMCG", "Personal Products", "Household Products", "Cigarettes & Tobacco Products", "Telecom - Services", "Telecom - Equipment & Accessories", "Diversified"],
        "leading_kpis": ["Agri/Dairy Input Basket (SMP, Raw Milk, Palm Oil, Sugar, Barley, Copra)", "Nielsen Rural vs Urban Volume Growth & Gross Margin Spread", "Telecom ARPU Trajectory, 5G Capex-to-Sales Peak & FCF Inflection"],
        "primary_sources": "NCDFI/GDT, Solvent Extractors/Agri Mandis, TRAI Subscription/AGR Reports, Nielsen/Kantar",
        "cycle_rule": "Dairy & Agri-Food behave as raw-material spread cyclicals (high timing alpha); Telecom/FMCG track ARPU/volume compounder trends",
    },
}


def main() -> None:
    clk = pd.read_csv(os.path.join(PIT_DIR, "all_sub_industries_cycle_clock_2026_12_02.csv"))
    with open(os.path.join(PIT_DIR, "track2_cycle_engine_results.json"), "r", encoding="utf-8") as fh:
        t2 = json.load(fh)

    sub_to_family = {}
    for fam, fdata in FAMILY_TEMPLATES.items():
        for s in fdata["sub_industries"]:
            sub_to_family[s] = fam

    all_63 = []
    for _, r in clk.iterrows():
        sn = r["sub_industry"]
        fam = sub_to_family.get(sn, "Control / Other" if sn == "Unclassified (Historical)" else "Unmapped")
        tmpl = FAMILY_TEMPLATES.get(fam, {})
        all_63.append({
            "sub_industry": sn,
            "value_chain_family": fam,
            "is_target_8": bool(r["is_target_8"]),
            "n_liq2_now": int(r["n_liq2_now"]),
            "live_stage_2026_12_02": r["live_stage_2026_12_02"],
            "dist_dma200_pct": None if pd.isna(r["dist_dma200_pct"]) else float(r["dist_dma200_pct"]),
            "breadth_200_pct": None if pd.isna(r["breadth_200_pct"]) else float(r["breadth_200_pct"]),
            "breadth_50_pct": None if pd.isna(r["breadth_50_pct"]) else float(r["breadth_50_pct"]),
            "rs_63d_pct": None if pd.isna(r["rs_63d_pct"]) else float(r["rs_63d_pct"]),
            "rs_126d_pct": None if pd.isna(r["rs_126d_pct"]) else float(r["rs_126d_pct"]),
            "is_sharpe_delta": None if pd.isna(r["is_sharpe_delta"]) else float(r["is_sharpe_delta"]),
            "lb_sharpe_delta": None if pd.isna(r["lb_sharpe_delta"]) else float(r["lb_sharpe_delta"]),
            "timing_beats_bh_both": bool(r["timing_beats_bh_both"]),
            "top3_live_leaders": "" if pd.isna(r["top3_live_leaders"]) else str(r["top3_live_leaders"]),
            "leading_kpis": DESK_8_SUMMARIES[sn]["kpis"] if sn in DESK_8_SUMMARIES else tmpl.get("leading_kpis", []),
            "primary_sources": tmpl.get("primary_sources", "NSE/BSE Filings"),
            "deep_desk": DESK_8_SUMMARIES.get(sn),
        })

    unmapped = [x["sub_industry"] for x in all_63 if x["value_chain_family"] == "Unmapped"]
    assert len(unmapped) == 0, f"Unmapped sub-industries: {unmapped}"

    payload = {
        "as_of_date": "2026-12-02",
        "total_buckets": len(all_63),
        "family_templates": FAMILY_TEMPLATES,
        "target_8_playbooks": DESK_8_SUMMARIES,
        "all_63_sub_industries": all_63,
        "portfolio_engine_benchmarks": {
            "is_2017_2023": t2["is_portfolios_2017_2023"],
            "lb_2024_2026": t2["lb_portfolios_2024_2026"],
        },
    }
    out_path = os.path.join(PIT_DIR, "sub_industry_playbook_schema.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Saved sub_industry_playbook_schema.json ({len(all_63)}/63 mapped, 0 unmapped)")


if __name__ == "__main__":
    main()
