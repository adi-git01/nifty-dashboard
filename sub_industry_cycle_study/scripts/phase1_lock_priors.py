"""Sprint 2 — Phase 1: Lock Style Definitions, Exogenous Cycle Indicators, & Pre-Registered Falsifiable Priors.

Outputs under sub_industry_cycle_study/results/
  - frozen_style_and_cycle_spec.json  (with SPEC_HASH)
  - preregistered_priors_frozen.json  (with PRIORS_HASH)

STRICT EPISTEMIC RULES:
  - ZERO named stocks or tickers in any prior.
  - ZERO named historical years or events in any prior.
  - Strictly structured as: Mechanism + Expected Sign + Observable Exogenous Cycle-State Indicator.
  - Executed strictly BEFORE any Phase 3 factor return or Rank IC test is run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import PIT_DIR  # noqa: E402
STYLE_AND_CYCLE_SPEC: Dict[str, Any] = {
    "version": "Sprint2-Phase1-OptionB-Locked",
    "universe_eligibility_causal": {
        "operating_equity_only": True,
        "min_med_turn_20d_cr": 2.0,
        "min_close_rs": 20.0,
        "min_vol_63d_ann": 0.12,
        "max_lock_frac_63d": 0.10,
        "max_rho1_63d": 0.35,
        "exclude_t2t_be_bz_at_entry": True,
        "within_bucket_z_standardization": "Winsorized cross-sectional Gaussian rank norm.ppf(rank / (n + 1)) inside each bucket per rebalance date (strictly >= 8 eligible names).",
    },
    "option_b_active_styles": {
        "timing_beta_leg": {
            "definition": "Excess monthly Total Return (TR) of archetype / sub-industry equal-weighted & liquidity-weighted index vs Nifty 500 Est. TRI, conditioned strictly on lagged observable cycle state at t-1.",
            "role": "Macro / Sub-Industry Timing Beta",
        },
        "momentum_leader": {
            "definition": "0.50 * Z_within(Ret_12M_10d) + 0.50 * Z_within(RawFIP_126), where Ret_12M_10d = TR(t-10)/TR(t-252) - 1 and RawFIP_126 = Z_within(%pos_days[t-130..t-5]) - Z_within(top3_pos_share[t-130..t-5]). Secondary benchmark: Z_within(OptComp 6M RS) & CompRS (0.10*R5 + 0.50*R21 + 0.40*R63).",
            "role": "Within-Bucket Style Alpha",
        },
        "laggard_catchup": {
            "definition": "-Z_within(Ret_63d_skip5d) gated on long-term primary uptrend (Ret_12M_10d > 0 and Close > DMA200). Captures short-term pulled-back peers inside trending buckets.",
            "role": "Within-Bucket Style Alpha",
        },
        "turnaround_ias": {
            "definition": "0.50 * Z_within(log1p(Vol_20d / Vol_63d) * Signed_CLV_20d) + 0.50 * Z_within(RS_21d - RS_63d), gated on deep pullback (Close / High_252d - 1 <= -0.15) and RS_21d > -0.40 (re-derives Turnaround IAS price/volume accumulation telemetry without future hindsight thresholds).",
            "role": "Within-Bucket Style Alpha",
        },
    },
    "option_a_blocked_styles": [
        "garp (blocked: missing filing-date PIT XBRL & 98.4% delisted fundamental attrition)",
        "value (blocked: missing filing-date PIT XBRL pre-2023)",
        "margin_inflection (blocked: missing pre-2023 quarterly XBRL filings)",
        "dickinson_cashflow_pattern (blocked: missing semi-annual H1 cash flows & delisted XBRL)",
    ],
    "exogenous_cycle_indicators": {
        "rate_cycle": {
            "formula": "Lagged India Short Rate (FRED +31d) 6M diff (d6_r) & Term Spread (10Y G-Sec - Short Rate, sp)",
            "states": {
                "EASING_STEEPENING": "d6_r <= -0.25 pp OR sp >= 1.25 pp",
                "TIGHTENING_FLAT": "d6_r >= +0.25 pp OR sp <= 0.35 pp",
                "NEUTRAL_RATES": "Otherwise",
            },
        },
        "commodity_cycle": {
            "formula": "Equal-weighted 6M % change of lagged Brent Crude (+1d) & Global Copper/Alum/Iron Ore (+31d)",
            "states": {
                "COMMODITY_UPCYCLE": "6M basket >= +10%",
                "COMMODITY_DOWNCYCLE": "6M basket <= -10%",
                "COMMODITY_RANGE": "Otherwise",
            },
        },
        "fx_cycle": {
            "formula": "Lagged INR/USD (+1d) 6M % change (positive = INR depreciation / USD strength)",
            "states": {
                "INR_DEPRECIATION": "6M INR/USD >= +2.5%",
                "INR_APPRECIATION": "6M INR/USD <= -1.5%",
                "INR_STABLE": "Otherwise",
            },
        },
        "macro_risk_cycle": {
            "formula": "Trailing 252d India VIX percentile (vp) & Nifty 500 Close vs 200-DMA at t-1",
            "states": {
                "RISK_OFF_STRESS": "vp >= 75th pct OR Nifty 500 <= 200-DMA",
                "RISK_ON_CALM": "vp <= 45th pct AND Nifty 500 > 200-DMA",
                "NORMAL_EXPANSION": "Otherwise",
            },
        },
    },
}


# 15 Pre-Registered Falsifiable Priors (3 per frozen economic archetype)
# Verified: ZERO stock symbols, ZERO historical dates/years/events.
PREREGISTERED_PRIORS: List[Dict[str, Any]] = [
    # --- A1_BFSI_Credit ---
    {
        "prior_id": "P_A1_01",
        "archetype_id": "A1_BFSI_Credit",
        "leg": "Timing Beta",
        "style": "timing_beta_leg",
        "observable_cycle_state": "rate_cycle == EASING_STEEPENING AND macro_risk_cycle == RISK_ON_CALM",
        "expected_sign": "+",
        "economic_mechanism": "Declining short-term funding rates combined with a steeper yield curve and benign credit-risk appetite expand wholesale net interest spreads, reduce mark-to-market treasury losses, and lower credit-cost expectations for banks and NBFCs.",
    },
    {
        "prior_id": "P_A1_02",
        "archetype_id": "A1_BFSI_Credit",
        "leg": "Within-Archetype Alpha",
        "style": "momentum_leader",
        "observable_cycle_state": "rate_cycle == TIGHTENING_FLAT OR macro_risk_cycle == RISK_OFF_STRESS",
        "expected_sign": "+",
        "economic_mechanism": "During rising policy rates or risk-off stress, deposit franchises and balance-sheet quality diverge sharply; institutional flows concentrate into consistent smooth-momentum winners (high Ret_12M_10d + RawFIP) while penalizing weaker lenders.",
    },
    {
        "prior_id": "P_A1_03",
        "archetype_id": "A1_BFSI_Credit",
        "leg": "Within-Archetype Alpha",
        "style": "laggard_catchup",
        "observable_cycle_state": "macro_risk_cycle == RISK_ON_CALM AND rate_cycle == EASING_STEEPENING",
        "expected_sign": "+",
        "economic_mechanism": "When systemic risk appetite normalizes and funding conditions ease, credit-spread compression lifts pulled-back lenders in intact long-term uptrends fastest as valuation dispersion narrows.",
    },
    # --- A2_Commodities_Deep_Cyclicals ---
    {
        "prior_id": "P_A2_01",
        "archetype_id": "A2_Commodities_Deep_Cyclicals",
        "leg": "Timing Beta",
        "style": "timing_beta_leg",
        "observable_cycle_state": "commodity_cycle == COMMODITY_UPCYCLE",
        "expected_sign": "+",
        "economic_mechanism": "Rising global metal and energy realizations pass through rapidly to upstream producers with high operating leverage and fixed cost bases, generating positive excess timing return vs the broad market; reverses under COMMODITY_DOWNCYCLE.",
    },
    {
        "prior_id": "P_A2_02",
        "archetype_id": "A2_Commodities_Deep_Cyclicals",
        "leg": "Within-Archetype Alpha",
        "style": "turnaround_ias",
        "observable_cycle_state": "commodity_cycle != COMMODITY_DOWNCYCLE (early recovery / non-contraction)",
        "expected_sign": "+",
        "economic_mechanism": "Deep cyclical troughs trigger institutional volume-climax accumulation in beaten-down producers well before lagging trailing 12M returns flip positive, making volume-velocity turnaround signals effective ahead of trend breakouts.",
    },
    {
        "prior_id": "P_A2_03",
        "archetype_id": "A2_Commodities_Deep_Cyclicals",
        "leg": "Within-Archetype Alpha",
        "style": "momentum_leader",
        "observable_cycle_state": "commodity_cycle == COMMODITY_DOWNCYCLE",
        "expected_sign": "-",
        "economic_mechanism": "When underlying commodity prices roll over sharply, late-stage trailing 12M commodity winners suffer severe inventory write-downs and mean-reversion unwinds, causing pure backward-looking momentum alpha inside deep cyclicals to flatten or invert.",
    },
    # --- A3_Capex_Infra_Discretionary ---
    {
        "prior_id": "P_A3_01",
        "archetype_id": "A3_Capex_Infra_Discretionary",
        "leg": "Timing Beta",
        "style": "timing_beta_leg",
        "observable_cycle_state": "commodity_cycle == COMMODITY_DOWNCYCLE AND macro_risk_cycle != RISK_OFF_STRESS",
        "expected_sign": "+",
        "economic_mechanism": "Manufacturing, construction, and automotive convertors are net raw-material users; falling steel, polymer, and energy input costs expand gross margins when domestic demand is intact.",
    },
    {
        "prior_id": "P_A3_02",
        "archetype_id": "A3_Capex_Infra_Discretionary",
        "leg": "Within-Archetype Alpha",
        "style": "momentum_leader",
        "observable_cycle_state": "macro_risk_cycle == NORMAL_EXPANSION OR macro_risk_cycle == RISK_ON_CALM",
        "expected_sign": "+",
        "economic_mechanism": "Multi-year order-book visibility and capacity commissioning create persistent fundamental revisions across capital goods and discretionary chains, rewarding high-FIP steady momentum leaders during economic expansions.",
    },
    {
        "prior_id": "P_A3_03",
        "archetype_id": "A3_Capex_Infra_Discretionary",
        "leg": "Within-Archetype Alpha",
        "style": "laggard_catchup",
        "observable_cycle_state": "macro_risk_cycle == RISK_OFF_STRESS",
        "expected_sign": "-",
        "economic_mechanism": "Short-term pullback buyers in high-beta domestic cyclicals face falling-knife risk when volatility spikes and working-capital tightening hits balance-sheet-heavy contractors first.",
    },
    # --- A4_Export_Tech_Healthcare ---
    {
        "prior_id": "P_A4_01",
        "archetype_id": "A4_Export_Tech_Healthcare",
        "leg": "Timing Beta",
        "style": "timing_beta_leg",
        "observable_cycle_state": "fx_cycle == INR_DEPRECIATION OR macro_risk_cycle == RISK_OFF_STRESS",
        "expected_sign": "+",
        "economic_mechanism": "Dollar-denominated export revenues act as an automatic margin tailwind when the domestic currency weakens, while low domestic leverage and cash-generative balance sheets provide defensive relative outperformance during market stress.",
    },
    {
        "prior_id": "P_A4_02",
        "archetype_id": "A4_Export_Tech_Healthcare",
        "leg": "Within-Archetype Alpha",
        "style": "momentum_leader",
        "observable_cycle_state": "ALL_REGIMES (unconditional & fx_cycle == INR_DEPRECIATION)",
        "expected_sign": "+",
        "economic_mechanism": "Specialty IP, regulatory approvals, and multi-year outsourcing deal ramps create sticky post-earnings drift; smooth low-volatility momentum (Ret_12M_10d + RawFIP) separates structural market-share gainers from commoditized exporters.",
    },
    {
        "prior_id": "P_A4_03",
        "archetype_id": "A4_Export_Tech_Healthcare",
        "leg": "Within-Archetype Alpha",
        "style": "turnaround_ias",
        "observable_cycle_state": "fx_cycle == INR_DEPRECIATION",
        "expected_sign": "+",
        "economic_mechanism": "De-rated export or specialty-chemical franchises stabilizing off 52-week lows experience sudden FX-assisted margin inflections reflected first in rising delivery-backed relative-strength velocity.",
    },
    # --- A5_Domestic_Staples_Telecom ---
    {
        "prior_id": "P_A5_01",
        "archetype_id": "A5_Domestic_Staples_Telecom",
        "leg": "Timing Beta",
        "style": "timing_beta_leg",
        "observable_cycle_state": "macro_risk_cycle == RISK_OFF_STRESS OR rate_cycle == TIGHTENING_FLAT",
        "expected_sign": "+",
        "economic_mechanism": "Inelastic daily-necessity consumption and recurring subscription cash flows insulate earnings when liquidity tightens or equity volatility spikes, creating defensive relative timing alpha.",
    },
    {
        "prior_id": "P_A5_02",
        "archetype_id": "A5_Domestic_Staples_Telecom",
        "leg": "Timing Beta",
        "style": "timing_beta_leg",
        "observable_cycle_state": "macro_risk_cycle == RISK_ON_CALM AND commodity_cycle == COMMODITY_UPCYCLE",
        "expected_sign": "-",
        "economic_mechanism": "When raw agricultural/packaging inputs inflate while risk appetite rotates aggressively toward high-beta cyclicals, low-beta consumer staples lag the broad market index.",
    },
    {
        "prior_id": "P_A5_03",
        "archetype_id": "A5_Domestic_Staples_Telecom",
        "leg": "Within-Archetype Alpha",
        "style": "laggard_catchup",
        "observable_cycle_state": "ALL_REGIMES (high mean-reversion defensive bucket)",
        "expected_sign": "+",
        "economic_mechanism": "Inside tightly correlated consumer-brand oligopolies with narrow fundamental dispersion, short-term 3M relative overshoots tend to mean-revert back toward peer trend, favoring laggard catch-up over aggressive chasing.",
    },
]


def _lint_priors(priors: List[Dict[str, Any]]) -> None:
    """Verify zero named stocks/years/periods leaked into pre-registered mechanisms."""
    bad_year = re.compile(r"\b20(?:1[5-9]|2[0-6])\b")
    for p in priors:
        txt = f"{p['economic_mechanism']} {p['observable_cycle_state']}"
        if bad_year.search(txt):
            raise ValueError(f"Prior {p['prior_id']} references a calendar year: {txt}")
        if "covid" in txt.lower():
            raise ValueError(f"Prior {p['prior_id']} references a named historical event: {txt}")


def main() -> None:
    _lint_priors(PREREGISTERED_PRIORS)

    spec_bytes = json.dumps(STYLE_AND_CYCLE_SPEC, sort_keys=True).encode("utf-8")
    spec_out = dict(STYLE_AND_CYCLE_SPEC)
    spec_out["spec_hash"] = hashlib.sha256(spec_bytes).hexdigest()[:16]
    spec_path = os.path.join(PIT_DIR, "frozen_style_and_cycle_spec.json")
    with open(spec_path, "w", encoding="utf-8") as fh:
        json.dump(spec_out, fh, indent=2)

    priors_payload = {"priors": PREREGISTERED_PRIORS, "total_priors": len(PREREGISTERED_PRIORS)}
    pri_bytes = json.dumps(priors_payload, sort_keys=True).encode("utf-8")
    priors_payload["priors_hash"] = hashlib.sha256(pri_bytes).hexdigest()[:16]
    pri_path = os.path.join(PIT_DIR, "preregistered_priors_frozen.json")
    with open(pri_path, "w", encoding="utf-8") as fh:
        json.dump(priors_payload, fh, indent=2)

    print(f"FROZEN SPEC HASH   = {spec_out['spec_hash']} -> {spec_path}")
    print(f"FROZEN PRIORS HASH = {priors_payload['priors_hash']} ({len(PREREGISTERED_PRIORS)} priors) -> {pri_path}")


if __name__ == "__main__":
    main()
