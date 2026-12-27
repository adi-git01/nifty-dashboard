# Nifty 500 Pre-Registered Study: Model A (Business Shrinkage) & Archetype Give-Back

- **Universe:** Nifty 500 ex-BFSI (`data/nifty500_list.csv`), **384 unique tickers**, **2585 stock-years** (FY2016–FY2025, PIT 92-day lag evaluated Sep 30).
- **Splits:** (1) Expanding Purged Walk-Forward (`fy_train <= fy_val - h - 1`, full embargo), (2) 5-Fold Sub-Industry (`sector_granular`) Group CV.
- **Features (≤5 DOF):** `g_firm` (trailing 3Y EBIT CAGR), `g_ind` (LOO sub-industry median), `z_cyc` (cyclical OPM 5Y z-position), `cfo_pat` (3Y cash conversion), `capg_spr` (1Y capex/asset growth minus industry).
- **Production Safety:** Fitted weights are **NOT** injected into `utils/valuation.py` unless a candidate passes every Red Team Kill Criterion.

## 1. Model A — Business Residual (`Δln EBIT`, Cross-Sectionally Demeaned)

### 1Y Horizon (n=2539, WF n=2001, WF FYs=[2020, 2021, 2022, 2023, 2024, 2025])
| Model | WF Mean IC | WF Dates+ | WF Med |Err| | WF R² OOS | GroupCV IC | GroupCV R² |
|---|---:|---:|---:|---:|---:|---:|
| Raw Firm Growth | -0.106 | 2/6 | 0.249 | -0.455 | -0.100 | -0.471 |
| 50/50 Firm+Ind Shrink | -0.089 | 2/6 | 0.220 | -0.199 | -0.079 | -0.210 |
| Model A (5-DOF Ridge) | +0.111 | 5/6 | 0.197 | +0.008 | +0.107 | +0.014 |

**Standardized 1Y Ridge coefs (sign check):** `{'g_firm': -0.0502, 'g_ind': 0.0059, 'z_cyc': -0.0139, 'cfo_pat': 0.0131, 'capg_spr': 0.0277}`

### 2Y Horizon (n=2153, WF n=1345, WF FYs=[2021, 2022, 2023, 2024])
| Model | WF Mean IC | WF Dates+ | WF Med |Err| | WF R² OOS | GroupCV IC | GroupCV R² |
|---|---:|---:|---:|---:|---:|---:|
| Raw Firm Growth | -0.148 | 1/4 | 0.423 | -1.040 | -0.172 | -1.035 |
| 50/50 Firm+Ind Shrink | -0.144 | 1/4 | 0.349 | -0.450 | -0.158 | -0.460 |
| Model A (5-DOF Ridge) | +0.151 | 4/4 | 0.290 | +0.022 | +0.163 | +0.031 |

**Standardized 2Y Ridge coefs (sign check):** `{'g_firm': -0.0954, 'g_ind': 0.01, 'z_cyc': -0.039, 'cfo_pat': 0.0035, 'capg_spr': 0.0362}`

## 2. Exit-Multiple Give-Back Test vs Red Team 5 Kill Criteria (Nifty 500, Monthly Prices 2021–2026)

### 1Y Horizon
| Variant | Miss % | Eq-Sector Miss % | Wins vs RW | Rank IC | Dates+ % | Date t-stat | P95 Cyclical Err % | Red Team Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `price_unchanged` | 30.4% | 33.9% | 0/5 | +nan | 0% | +nan | 127.9% | **NULL BENCHMARK** |
| `m0_spot` | 32.7% | 35.9% | 2/5 | -0.037 | 40% | -0.68 | 132.9% | **KILL** |
| `rich_0.50` | 31.1% | 33.8% | 2/5 | -0.037 | 40% | -0.68 | 130.1% | **KILL** |
| `archetype_gamma` | 31.1% | 34.0% | 2/5 | -0.108 | 20% | -2.61 | 126.2% | **KILL** |

### 2Y Horizon
| Variant | Miss % | Eq-Sector Miss % | Wins vs RW | Rank IC | Dates+ % | Date t-stat | P95 Cyclical Err % | Red Team Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `price_unchanged` | 54.3% | 61.5% | 0/4 | +nan | 0% | +nan | 279.8% | **NULL BENCHMARK** |
| `m0_spot` | 58.1% | 61.7% | 2/4 | -0.061 | 50% | -0.63 | 305.7% | **KILL** |
| `rich_0.50` | 50.9% | 57.4% | 2/4 | -0.061 | 50% | -0.63 | 278.3% | **KILL** |
| `archetype_gamma` | 52.3% | 59.4% | 2/4 | -0.150 | 25% | -1.87 | 289.1% | **KILL** |

## 3. Data Notes & Limits
- `data/monthly_prices.csv` starts `2021-01-01`, giving 5 annual 1Y cohorts (Sep 2021–Sep 2025) and 4 annual 2Y cohorts (Sep 2021–Sep 2024) for price/multiple tests; fundamentals span FY2016–FY2025 (full 10Y panel for Model A).
- Universe is today's Nifty 500 membership (survivorship bias acknowledged per `analysis/valuation_study/REPORT.md`).
- Zero BFSI stocks included in the EBIT operating model; BFSI remains on the Excess-Return P/B track.
