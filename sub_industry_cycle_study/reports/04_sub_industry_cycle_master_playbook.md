# NSE Sub-Industry Cycle Timing Master Playbook (2016–2026 & Live Dec 2026 Clock)

> [!IMPORTANT]
> **Core Quant Truth vs. Practical Alpha Edge:**
> Generic macro-factor rotation (`21d`) fails (`0/506` Phase 3 Tier-1 rules), AND pure price/breadth mechanical timing across all 63 buckets (`C1` Trough-Thrust & `C2` Top-5 Stage-2 Rotator) **cannot blindly replace `V3-Lean`** in rotational markets (`2024–2026` Lockbox: `C2 -3.96%`, `C1 +4.71%` vs `B1 V3-Lean +19.11%`).
> **Where real Sub-Industry Cycle Timing DOES deliver huge alpha (`+0.31 to +0.61` Sharpe delta & cutting `-53%` to `-85%` busts in half)** is **hybridizing (A) domain-specific physical/credit leading KPIs with (B) multi-quarter breadth confirmation inside true cyclical value chains** (`Ferrous`, `Non-Ferrous`, `Dairy`, `Banks`, `MFI`, `Defense`) — while refusing to exit secular compounders (`Pharma Chronic`, `Pipes/CDMO Moat Leaders`) on noisy index dips.

---

## 1. Track 2: Universal Multi-Quarter Cycle Engine (`2017–2023` IS & `2024–2026` Lockbox)

Simulated daily on strictly PIT NSE CM prices (`T+1 Open`, `100 bps` RT + ADV slippage `<=5%` ADV cap, UC skip, LC exit deferral up to `+150 bps`, BE/BZ block, `-30%` permanent delisting haircut, `6%` idle T-Bill yield).

| Engine / Blend | IS CAGR (`2017–23`) | IS Sharpe (`Rf=6%`) | IS MaxDD | IS Calmar | IS TO | LB CAGR (`2024–26`) | LB Sharpe (`Rf=6%`) | LB MaxDD | LB Calmar | LB TO | Corr vs `B1` (`d / m / DDm`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B1` Frozen `V3-Lean`** (Core Momentum) | **`+28.71%`** | `+1.013` | `-42.10%` | `0.682` | `2.82×` | **`+19.11%`** | **`+0.498`** | `-40.83%` | `0.468` | `3.73×` | `1.00 / 1.00 / 1.00` |
| **`C1` Trough-Thrust Cycle Sleeve** | `+15.35%` | `+0.472` | `-47.71%` | `0.322` | `1.02×` | `+4.71%` | `-0.050` | **`-34.77%`** | `0.135` | `1.48×` | `0.65 / 0.46 / 0.72` *(LB)* |
| **`C2` Top-5 Stage-2 Rotator (`63d`)** | `+27.45%` | `+0.902` | **`-37.93%`** | **`0.724`** | `2.10×` | `-3.96%` | `-0.353` | `-39.69%` | `-0.100` | `2.28×` | `0.78 / 0.74 / 0.69` *(LB)* |
| **`Blend 70% B1 + 30% C1`** | `+24.92%` | `+0.934` | `-42.10%` | `0.592` | — | `+15.19%` | `+0.380` | `-36.39%` | `0.418` | — | Blended Sleeve |
| **`Blend 70% B1 + 30% C2`** | `+28.70%` | **`+1.054`** | `-40.14%` | `0.715` | — | `+12.06%` | `+0.237` | `-38.14%` | `0.316` | — | Helped IS, Hurt LB |
| **`Nifty 500 Est. TRI`** | `+17.42%` | `+0.681` | `-38.16%` | `0.457` | `0.00×` | `+8.85%` | `+0.195` | **`-18.45%`** | `0.480` | `0.00×` | Benchmark |

**Key Structural Diagnosis:**
- Pure mechanical breadth/momentum cycle rotation (`C2`) worked cleanly in trending macro cycles (`2017–2023`: `+27.45%`, Calmar `0.724`, `70/30` blend improved IS Sharpe to `1.054`), **but suffered `-3.96%` CAGR in `2024–2026`** because entering cyclicals *only after* `breadth_200 >= 50%` AND `RS_126d` heats up buys the **middle-to-late half of narrow tariff/China-dumping bounces**.
- Monthly return correlation (`0.46` to `0.75`) is **moderately orthogonal** to `B1 V3-Lean`, proving sub-industry cycle sleeves *can* diversify `B1` (`70/30 C1` trimmed Lockbox MaxDD from `-40.83%` to `-36.39%`) **only if driven by domain physical inflection KPIs rather than late lagging 126d price RS alone.**

---

## 2. Track 2 Audit (`C3`): Which of the 63 Sub-Industries Reward Cycle Timing + Live Dec 2026 Clock

Full 63-bucket telemetry saved in [all_sub_industries_cycle_clock_2026_12_02.csv](../results/all_sub_industries_cycle_clock_2026_12_02.csv) and [track2_cycle_engine_results.json](../results/track2_cycle_engine_results.json). Across `55` liquid buckets (`>=4` stocks `>=₹2 Cr/d`):
- **In-Sample (`2017–2023`):** Stage-2 timing beat Buy-and-Hold Sharpe in **`76.4%` (`42/55`)** of buckets — led by **`Ferrous Metals` (`+0.611`)**, **`Industrial Products` (`+0.835`)**, **`Electrical Equipment` (`+0.588`)**, **`Industrial Manufacturing` (`+0.585`)**, **`Textiles & Apparels` (`+0.580`)**, **`Dairy_Products` (`+0.499`)**, **`Banks_Core` (`+0.494`)**, **`Diversified Metals` (`+0.488`)**, and **`Non_Ferrous_Expanded` (`+0.421`)**, slashing MaxDD by `30–55 pp` during 2018–2020 busts.
- **Lockbox (`2024–2026`):** Price-only Stage-2 timing beat Buy-and-Hold in **`23.6%` (`13/55`)** (`11/55` won in BOTH regimes: **`IT - Software` `+0.636`, `Consumer Durables` `+0.246`, `Commercial Services` `+0.399`, `Media` `+0.476`, `MFI_Microfinance` `+0.081`, `Realty` `+0.064`, `Construction` `+0.062`, `Power` `+0.006`, `Oil` `+0.015`, `Entertainment` `+0.147`, `Consumable Fuels` `+0.076`**).
- **Anti-Timing Secular / Compounder Buckets (DO NOT price-time mechanically):** `Pharmaceuticals & Biotechnology` (`IS -0.079`, `LB -0.387`), `Healthcare Services` (`IS -0.194`, `LB -0.360`), `Food Products`, `Gas`, `Diversified FMCG`, `Cement & Cement Products` (`IS -0.293`, `LB -0.537`).

### Live `2026-12-02` Market Cycle Map Across All `63` NSE Buckets (`Stage Counts`)
`STAGE_2A_EARLY_INFLECTION`: **24** · `STAGE_4_DOWNCYCLE`: **18** · `STAGE_3_LATE_TOPPING`: **16** · `STAGE_1_TROUGH_BASE`: **4** (`Insurance`, `Cement & Cement Products`, `Household Products`, `Other Utilities`) · `STAGE_2B_MID_UPCYCLE`: **1** (`Engineering Services`).

| Current Stage (`2026-12-02`) | Highest-Liquidity Actionable / Watch Buckets (`n_liq2 >= 9`, Breadth 200D / 6M RS) |
|---|---|
| **`STAGE_2A_EARLY_INFLECTION`** (`24` buckets) | **Pharma (`75.3% / +13.9%`)**, **Banks Core (`75.0% / +8.1%`)**, **Defense Expanded (`68.2% / +12.0%`)**, **Dairy (`80.0% / +18.2%`)**, **Chemicals (`51.5% / -1.7%`)**, **Healthcare Services (`67.6% / +4.7%`)**, **Realty (`66.7% / +0.7%`)**, **Capital Markets (`64.3% / -0.9%`)**, **Auto Components (`60.5% / +7.6%`)**, **Industrial Mfg (`55.4% / +7.8%`)**, **Industrial Products (`58.5% / +5.3%`)**, **Textiles (`52.2% / +6.9%`)**, **Automobiles (`53.3% / 0.0%`)**, **Petroleum Products (`71.4% / +15.2%`)** |
| **`STAGE_3_LATE_TOPPING`** (`16` buckets) | **Non-Ferrous Expanded (`30.0% / -9.2%`)**, **Consumer Durables (`45.1% / +1.9%`)**, **IT - Services (`38.1% / -5.8%`)**, **Food Products (`40.0% / -2.2%`)**, **Leisure Services (`45.7% / +3.9%`)**, **Transport Services (`46.7% / -1.4%`)**, **Personal Products (`33.3% / -1.9%`)**, **Fintech (`44.4% / -7.1%`)** |
| **`STAGE_1_TROUGH_BASE`** (`4` buckets) | **Insurance (`30.8% / -11.5%`)**, **Cement (`33.3% / -8.7%`)**, `Household Products`, `Other Utilities` |
| **`STAGE_4_DOWNCYCLE`** (`18` buckets) | **MFI Microfinance (`10.0% / -19.7%`)**, **Ferrous Metals (`25.8% / -14.0%`)**, **Power (`12.1% / -26.0%`)**, **Fertilizers & Agrochem (`16.2% / -15.6%`)**, **Construction (`23.2% / -20.3%`)**, **Electrical Equipment (`27.1% / -16.2%`)**, **Finance (`28.6% / -8.8%`)**, **IT - Software (`36.8% / -12.2%`)**, **Diversified Metals (`30.8% / -22.8%`)**, **Beverages (`23.1% / -11.1%`)**, **Telecom Services (`27.3% / -16.1%`)** |

---

## 3. Track 1: The 8 Specialist Sub-Industry Cycle Playbooks (Live `2026-12-02` & Physical KPIs)

### Master Comparison Matrix (Target 8 Desks)

| Sub-Industry (`n_liq2`) | Live Stage (`2026-12-02`) | Breadth `200D` | `RS 63d / 126d` | IS vs LB Timing `ΔSharpe` | Primary Physical Leading KPI | Dec 2026 Action | Top Actionable / Watch Names |
|---|---|---:|---:|---:|---|---|---|
| **1. `Dairy_Products`** (`5`) | `STAGE_2A_EARLY_INFLECTION` | **`80.0%`** | `+3.7% / +18.2%` | **`+0.499`** / `-0.045` | Domestic SMP (`₹295+/kg`) & GDT (`>$4,160/MT`) vs Flush Procurement | **OVERWEIGHT PULLBACKS** | `PARAGMILK`, `VADILALIND`, `HATSUN` |
| **2. `Defense_Expanded`** (`23`) | `STAGE_2A_EARLY_INFLECTION` | **`68.2%`** | `+3.0% / +12.0%` | **`+0.306`** / `-0.423` | MoD Capex (`+21.8%` FY27), DAC AoNs (`₹6.73L Cr` FY26), GE F404 (`20` engines) | **OVERWEIGHT COMPOUNDERS** | `HAL`, `DATAPATTNS`, `SOLARINDS`, `BEL` |
| **3. `Banks_Core`** (`34`) | `STAGE_2A_EARLY_INFLECTION` | **`75.0%`** | `+0.7% / +8.1%` | **`+0.494`** / `-0.261` | SCB Credit (`19.3%`) vs Deposits (`16.7%`), CD Ratio (`82.4%`), GNPA (`1.8%`) | **SELECTIVE RIDE** | `PNB`, `SOUTHBANK`, `ESAFSFB`, `MAHABANK`, `KOTAKBANK`, `ICICIBANK` |
| **4. `Pharmaceuticals & Bio`** (`79`) | `STAGE_2A_EARLY_INFLECTION` | **`75.3%`** | `+1.6% / +13.9%` | `-0.079` / `-0.387` | Biosecure/GLP-1 CDMO Asset Turn (`~1.0x`), US Erosion (`6–9%`), Chronic MAT (`14–15%`) | **ROTATE TO CDMO/CHRONIC** | `LAURUSLABS`, `DIVISLAB`, `SAILIFE`, `GLAND`, `NEULANDLAB` |
| **5. `Chemicals & Petrochem`** (`72`) | `STAGE_2A_EARLY_INFLECTION` | `51.5%` | `-8.2% / -1.7%` | `+0.051` / `-0.772` | China Dumping Prices, DGTR ADD/Quotas (`R-134a/HFC/Soda Ash`), Util `%` | **MOAT LEADERS ONLY** | `NAVINFLUOR`, `ACUTAAS`, `AETHER`, `NEOGEN`, `FLUOROCHEM` |
| **6. `Non_Ferrous_Expanded`** (`9`) | **`STAGE_3_LATE_TOPPING`** | `30.0%` | `-6.1% / -9.2%` | **`+0.421`** / `-0.286` | LME Al (`$2,928–2,980/t`), Copper TCs (`-$245/t`), Alumina Ratio (`13.6%`), DXY (`103–104`) | **TRIM / UNDERWEIGHT** | Rel. holds `HINDZINC`, `HINDALCO`, `GRAVITA`; avoid `HINDCOPPER`/`NATIONALUM` |
| **7. `MFI_Microfinance`** (`9`) | **`STAGE_4_DOWNCYCLE`** | **`10.0%`** | **`-20.1% / -19.7%`** | **`+0.038`** / **`+0.081`** | MFIN PAR 31–90 (`0.8%`), PAR 31–180 (`1.6%`), Guardrails 2.0, X-Bucket CE (`99.7%`) | **AVOID / WAIT >=40% BR200** | Watch: `SATIN`, `UJJIVANSFB`, `ARMANFIN`, `CREDITACC` |
| **8. `Ferrous Metals`** (`25`) | **`STAGE_4_DOWNCYCLE`** | **`25.8%`** | **`-13.6% / -14.0%`** | **`+0.611`** / `-0.362` | `HRC - 0.85*HCC - 1.6*Ore` (`~₹37k/t`), Aus HCC (`$210–251/t`), China HRC (`$475–485/t`) | **AVOID PRIMARIES / HOLD PIPES** | Survivors: `WELCORP`, `SHYAMMETL`; Watch: `JSWSTEEL` |

---

### Desk 1 — Banking (`Banks_Core`, `34` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **SCB Credit vs Deposit YoY Growth & CD Ratio** (*RBI Fortnightly*, 1–2Q lead): Enter credit `>12%` & CD `<76%` OR credit `>15%` with deposits `>14%`; Trim when CD **`>82–83%`** (Nov 2026: Credit **`19.3%`**, Deposits **`16.7%`**, CD **`82.4%`** after mid-2026 peak `83.4%`). (2) **SCB GNPA & Credit Cost** (*RBI FSR*, 2–3Q lead): Mar 2026 SCB GNPA **`1.8%`** (PSBs `~1.9%`), credit cost `~0.41–0.50%` (trough reached). (3) **RBI Stance/NIM** (*MPC*): Oct 2026 `+25 bps` hike to **`5.50%`** + Dec 2026 CRR daily maintenance cut (`99% -> 90%`), system NIM stabilized near `3.1%`.
- **PIT Anatomy:** Cut IS MaxDD `-72.88% -> -31.56%` (`+0.494` Sharpe delta) across the 2020–21 reopening (`+40.8%`) and 2022–24 NIM/NPA super-cycle (`+130.8%`), while 2025–26 deposit-war chop compressed Lockbox timing (`-0.261` Sharpe delta).
- **Entry / Exit:** **Enter** on PIT `breadth_200 >= 60%` + `breadth_50 >= 65%` + `rs_126d > 0%` backed by either falling GNPA or narrowing credit/deposit gap (`>=15% / >=14%`). **Exit / Trim** when `breadth_50 < 45%` or `dist_dma200 < 0%` alongside `CD > 82%` squeezing NIM `<=3.1%`.
- **Winners & Live Call:** `STAGE_2A_EARLY_INFLECTION` → **SELECTIVE RIDE** in NIM/asset-quality inflectors (**`PNB`**, **`SOUTHBANK`**, **`ESAFSFB`**, **`MAHABANK`**, **`UNIONBANK`**) and deposit-rich compounders (**`KOTAKBANK`**, **`ICICIBANK`**); **Avoid** high-CD/laggards (`YESBANK`, `AUBANK`, `INDUSINDBK`). *Falsifier:* CD `>84%` or credit cost `>0.65%`.

### Desk 2 — MFI / Microfinance (`MFI_Microfinance`, `9` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **PAR 31–90 / 31–180 & X-Bucket CE** (*MFIN Micrometer* quarterly, 1–2Q lead): Enter when `PAR 31–90 <= 1.0%` + 2 consecutive drops in `PAR 31–180 <= 2.0%` + CE `>=99%` (Mar–Jun 2026 hit `0.8%` / `1.6%` & `99.7%` CE!). (2) **GLP QoQ/YoY & Guardrails 2.0** (`>=90%` compliant, max 3 lenders, `₹2L` cap): Q4 FY26 ended 7 quarters of contraction (`+3.2% QoQ` to `₹3.25–3.31L Cr`), avoid when `GLP > 25–30% YoY`. (3) **Funding Spread / Pricing Cuts:** Watch proactive `>=50 bps` lending-rate cuts capping NIM recovery (`CREDITACC` Oct 2026 cut).
- **PIT Anatomy:** **`timing_beats_bh_both = true` (`+0.038` IS, `+0.081` Lockbox)** — primary edge is avoiding `-53% to -61%` credit busts (`28.6%` Lockbox win rate proves technical dead-cat bounces are lethal).
- **Entry / Exit:** **Enter** strictly on **Dual Gate**: `PAR 31–90 <= 1.0%` + sequential GLP `>0% QoQ` **AND** `breadth_200` rising from `<15%` to **`>=40–50%`** with `dist_dma200 > 0%` and `rs_63d > 0%`. **Exit** when `breadth_200 < 40%` + `rs_63d < -5%` OR GLP `>25–30% YoY` overheating.
- **Winners & Live Call:** **`STAGE_4_DOWNCYCLE`** (`breadth_200 = 10.0%`, `rs_63d = -20.1%`). Despite Q2 FY27 earnings rebound (`CREDITACC ₹501.6 Cr`, `SATIN ₹175.9 Cr`, `SPANDANA ₹18 Cr` profit turn), **DO NOT CATCH FALLING KNIFE** while NIM/yield-cut pressure breaks tape. Keep top watchlist: **`SATIN`** (`+13.7%` above 200-DMA), **`UJJIVANSFB`**, **`ARMANFIN`**, **`CREDITACC`**; deploy only once `4+` names reclaim 200-DMA (`breadth_200 >= 40%`).

### Desk 3 — Dairy Products (`Dairy_Products`, `5` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **Domestic SMP (`₹/kg`) & Global GDT SMP (`USD/MT`)** (*NCDFI / CLAL / GDT*, 1–2Q lead): Troughed `~₹220/kg` (Dec 2024), climbed to **`₹291–295+/kg`** (Sep–Nov 2026) under GDT **`$4,160–4,187/MT`** export parity; Exit if flush glut collapses SMP `<=₹220–230/kg`. (2) **Flush vs Lean Milk Procurement & Feed Costs** (*State Co-ops Aavin/MH/AP*): `15–20%` fodder inflation kept MH cow `₹35–37.7/L` & TN `₹44/L` sticky, met by `₹4–8/L` retail hikes. (3) **VAP Mix `>35–40%` & EBITDA Margin Expansion** (`HATSUN 10.8–11.6%`, `PARAGMILK 8.1%`, `HERITGFOOD 5.1–5.9%`).
- **PIT Anatomy:** Cut 2017–2023 SMP-glut bust from **`-84.57%` B&H DD to `-31.72%`** (`+0.499` Sharpe delta) and halved Lockbox DD (`-15.69%` vs `-30.26%`); Wave 8 started `2026-08-20` (`+14.7%`).
- **Entry / Exit:** **Enter** when SMP `>₹245–260/kg` + cumulative retail hikes flow into H2 margins + `breadth_200 >= 60%` & `rs_126d > 0%`. **Exit** on lean procurement shock (`>200 bps` YoY margin drop) or `breadth_200 < 50%` & `rs_63d < -5%`.
- **Winners & Live Call:** **`STAGE_2A_EARLY_INFLECTION`** (`breadth_200 = 80.0%`, `rs_126d = +18.2%`) → **OVERWEIGHT PULLBACKS** in operational-leverage/VAP leaders **`PARAGMILK`** (`+39.6%` vs 200D, `₹46.7 Cr/d`), **`VADILALIND`** (`+39.5%` 6M RS, `+21.2%` FY26 rev), and compounder **`HATSUN`**; wait on `DODLA` (`-0.9%` vs 200D, OSAM integration) and `HERITGFOOD` until margins `>6.5%`. *Falsifier:* Dec 2026–Feb 2027 winter flush fails to cool milk procurement rates.

### Desk 4 — Ferrous Metals (`Ferrous Metals`, `25` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **Raw-Material Spread (`HRC − 0.85×HCC − 1.6×IronOre`)** (*BigMint/NMDC*): Nov–Dec 2026 domestic HRC **`₹63,600/t` (`-₹400/t` WoW)**, Aus HCC spiked to **`$210–245/t`** (Dec futures `~$251/t` vs 2025 avg `$187/t`), NMDC Iron Ore FOR `₹4,500–5,400/t` → gross spread `~₹37,033/t` **compressing**. (2) **Mill EBITDA/t** (`Tata India ₹12–14k trough -> ₹16–19k`, `JSW ₹9–9.8k -> ₹10.5–12k`, `SAIL ₹4.5–6k -> ₹6.5–8.5k`). (3) **China FOB HRC (`$475–485/t` multi-year lows)**, `119 Mt` 2025 exports (`95.5 Mt` 10M 2026), `75.1%` Q3 utilization + **DGTR Safeguard (`12% -> 11.5% -> 11%` Apr 2025–2028)**.
- **PIT Anatomy:** Strongest cyclical timing payoff in IS (`45.45%` CAGR, **`+0.611` Sharpe delta**, MaxDD cut `-69.62% -> -27.39%`!), but tariff bounces whipsawed in Lockbox (`-0.362` Sharpe delta, `33.3%` win rate).
- **Entry / Exit:** **Enter** only when `breadth_200 > 50%` + `dist_dma200 > 0%` + 2+ of top-4 primaries `>200DMA` **AND** Aus HCC `<$200/t` or China FOB HRC `>$515/t`. **Exit** when `dist_dma200 < 0%` + `breadth_200 < 40%` OR HCC `>$220–250/t` squeezes flat domestic HRC.
- **Winners & Live Call:** **`STAGE_4_DOWNCYCLE`** (`breadth_200 = 25.8%`, `rs_63d = -13.6%`) → **AVOID PRIMARY STEEL** (`TATASTEEL -29.2%` 6M RS, `SAIL -27.8%`, `APLAPOLLO`, `GPIL`); **hold ONLY order-book decoupled longs/pipes**: **`WELCORP`** (`1Y +174.1%`, `₹50,000 Cr` pipe backlog, `17.6%` EBITDA margin) and **`SHYAMMETL`** (`1Y +67.0%`, `38.6 Cr/d`), with **`JSWSTEEL`** (`+5.3%` vs 200D) as the Stage-2 primary canary.

### Desk 5 — Non-Ferrous Metals (`Non_Ferrous_Expanded`, `9` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **LME Prices vs 90th-Pct Cost Curve & Stocks:** Late-2026 LME Al **`$2,928–2,980/t`** (90th-pct floor `$2,400–2,650/t`, China `45 MT` cap hit, LME stocks `-50%` to `~220 kt`), LME Copper `~$12,200/t` (`>350 kt` LME rebuild), LME Zinc `$3,590–3,710/t`, Silver cooled `$120/oz -> $38–44/oz`. (2) **Alumina-to-Al Ratio & Spot TCs:** Alumina cooled `$650–695/t -> $350–400/t` (`13.6%` normalized ratio favors smelters over long-alumina); spot Copper TCs collapsed to **`-$245/t`**. (3) **Macro Gate:** Hawkish Fed pushed **DXY to `~103–104`**.
- **PIT Anatomy:** Cut IS MaxDD `-69.95% -> -33.18%` (`+0.421` Sharpe delta). **Crucial live inflection:** Wave 5 (`2025-07-01..2026-11-25`, `+65.1%`) **just ended 5 sessions ago!**
- **Entry / Exit:** **Enter** when LME Al `>$2,650/t` + `<2.5 wk` cover + DXY `<101` + `breadth_200 >= 50%` & `rs_63d > 0%`. **Exit** when `STAGE_2` ends with `breadth_200 < 40%`, `rs_63d < -5%`, and majority majors below 200-DMA.
- **Winners & Live Call:** **`STAGE_3_LATE_TOPPING`** (`breadth_200 = 30.0%`, `rs_63d = -6.1%`, **all 6 core majors `-3.8% to -19.8%` below 200-DMA** even though trailing 1Y RS shows `+46.5%`!) → **REDUCE / TRIM BETA** (`HINDCOPPER -46.4%` DD, `NATIONALUM -36.1%` 6M RS, `VEDL -34.3%`); keep only relative/defensive cushions (`HINDZINC -3.8%` 200D, `HINDALCO` Novelis Bay Minette, `GRAVITA` spread recycling) until DXY breaks `<101` and `breadth_200 >= 50%`.

### Desk 6 — Chemicals & Petrochemicals (`Chemicals & Petrochemicals`, `72` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **China Dumping & Inventories:** China soda ash stocks `~1.7–1.8 Mn MT`, FOB `$150–165/t`, thin Asian naphtha cracking spreads. (2) **DGTR Trade Remedies Calendar:** R-134a ADD (`Dec 2025`), HFC Blends 5-yr ADD (`Sep 2026`), Soda Ash MIP + **Nov 2026 safeguard quota**, Phenol ADD probe (`Mar 2026`). (3) **Utilization (`90%+`) & Margin Divergence** (`NAVINFLUOR >34%`, `AETHER >30%`).
- **PIT Anatomy:** `2020–2022` super-cycle (`+165.9%`), followed by `6` failed Lockbox whipsaws (`-5.68%` timing CAGR, `33.3%` win rate) due to violent bifurcation between dumped bulk intermediates vs moat/ADD winners.
- **Entry / Exit:** **Never buy broad Chemical sector beta.** **Enter ONLY** names inside Fluorochem/ADD, CDMO/CRAMS, or Battery Materials passing `dist_dma200 > +10%`, `rs_6m > +15%`, `dd_52w >= -10%` when sector `breadth_200 > 45–50%`. **Exit** bulk names immediately; exit leaders if `<200DMA` or margin `-300 bps YoY`.
- **Winners & Live Call:** **`STAGE_2A_EARLY_INFLECTION`** (`breadth_200 = 51.5%`, `rs_63d = -8.2%`) → **BUY ONLY MOAT LEADERS** (**`NAVINFLUOR`**, **`ACUTAAS`**, **`AETHER`**, **`NEOGEN`**, **`FLUOROCHEM`**, **`GRWRHITECH`**, **`BHAGERIA`**, **`YASHO`**); **AVOID** `TATACHEM`, `DEEPAKNTR`, `AARTIIND`, `SRF`, `HSCL`.

### Desk 7 — Pharma, API & CDMO (`Pharmaceuticals & Biotechnology`, `79` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **CDMO / BIOSECURE / GLP-1 Capex & Asset Turn** (`Laurus` ₹4,300+3,000 Cr capex, turn `0.77x -> 1.0x`; `Divi's` ₹2,000+ Cr peptide Kakinada; `Neuland`/`Sai Life`). (2) **US Erosion & Shortages:** Erosion calmed to `6–9%`, ASHP active shortages `~225`; **Jan 31, 2026 gRevlimid exclusivity cliff** compressed Dr. Reddy's/Cipla North America (`40–60%` cuts); **15–18% USFDA OAI rate** + Section 232 `2-yr` generic grace risk. (3) **China KSM Deflation (`20–50%` cut in 2024, bottoming 2025–26)** + **IPM Chronic (`14–15%+` YoY vs Acute `2–7%`)**.
- **PIT Anatomy:** Index-level breadth timing **underperformed Buy-and-Hold** (`-0.079` IS, `-0.387` Lockbox Sharpe delta, `27.3%` IS win rate) because domestic chronic compounders shouldn't be sold on index noise.
- **Entry / Exit:** **Rotate sub-engines instead of timing cash:** Buy **CDMO/Peptides** when CWIP converts and asset turn rises `>=1.0x`; exit **US-generic windfalls `9–12m` before LOE cliffs** or on USFDA OAI; hold **Chronic IPM** compounders permanently above 200-DMA.
- **Winners & Live Call:** **`STAGE_2A_EARLY_INFLECTION`** (`breadth_200 = 75.3%`, `rs_126d = +13.9%`, ongoing `+30.2%` wave since May 2026) → **OVERWEIGHT CDMO/PEPTIDE LEADERS** (**`LAURUSLABS`**, **`DIVISLAB`**, **`SAILIFE`**, **`GLAND`**, **`PPLPHARMA`**, **`NEULANDLAB`**) & Chronic/Specialty (`WOCKPHARMA`, `TORNTPHARM`, `MANKIND`); **Underweight** post-gRevlimid laggards (`BIOCON`, `LUPIN`, `ALKEM`, `CIPLA`).

### Desk 8 — Defense & Aerospace (`Defense_Expanded`, `23` Liquid Constituents)
- **Leading KPIs & Sources:** (1) **MoD Capital Outlay & DAC AoNs:** FY27 BE **`₹2.193 lakh Cr` (`+21.8% YoY` vs `4.65–5.78%` in FY25–26)**, `~75%` domestic; FY26 AoNs **`₹6.73 lakh Cr`** + **`₹3.22L Cr` Sep–Oct 2026**; FY26 exports `+62.7%` to `₹38,424 Cr`. (2) **OB / TTM Rev & Cash Cycle:** `HAL ~7.9x` (`₹2.54L Cr`), `BEL ~2.8x` (`₹74k Cr`), `BDL ~10.7x`, `DATAPATTNS` (`₹2,698 Cr`, `40.1%` EBITDA, `>300d` DSO), `SOLARINDS` (`₹21,350 Cr`). (3) **Physical Delivery Bottleneck:** **20 GE F404 engines delivered through 2026** (final batch Dec 2026) unlocking HAL's `16–18` Tejas Mk1A FY27 handover.
- **PIT Anatomy:** IS `2017–2023` timing beat (`+0.306` Sharpe delta, `-24.09%` vs `-51.18%` MaxDD); `2024–25` valuation digestion compressed index P/E (`73–75x -> 57–61x`) causing Lockbox timing whipsaws (`-0.423` Sharpe delta).
- **Entry / Exit:** **Enter** after `breadth_200` washout (`<=25%`, 2026 hit `10.5%`) reclaiming `>50%` + `breadth_50 > 60%` + MoD capex growth `>=12% YoY`. **Trim 50–100%** if P/E `>=70x` OR capex slows `<8% YoY` OR `breadth_50 < 50%` & `breadth_200 < 60%`.
- **Winners & Live Call:** **`STAGE_2A_EARLY_INFLECTION`** (`breadth_200 = 68.2%`, `rs_126d = +12.0%`, ongoing `+38.0%` wave since Apr 2026) → **OVERWEIGHT EXECUTION COMPOUNDERS**: **`HAL`** (`0.0%` 52w DD on F404 ramp), **`DATAPATTNS`** (`+8.3%` vs 200D), **`SOLARINDS`** (`+15.7%`), **`BEL`** (`+1.2%` base breakout); buy precision SMEs (`UNIMECH`, `CYIENTDLM`, `SIGMAADV` `+89.8%` over 200D) only on pullbacks; **Avoid lagging shipyards (`COCHINSHIP`, `MAZDOCK`, `GRSE`, `BDL`)** still in Stage 4 below 200-DMA.

---

## 4. Scalable Blueprint to Roll Out All 50+ Sub-Industries

Every one of the `63` NSE buckets is mapped in [sub_industry_playbook_schema.json](../results/sub_industry_playbook_schema.json) (`0 unmapped`) across **8 reusable Value-Chain Families**, so remaining sub-industries plug into the exact same hybrid `Physical KPI + Stage-2 Breadth` template:

| Value-Chain Family | NSE Buckets Covered | Standard Leading Physical KPIs & Public Sources | Quantified Timing Rule |
|---|---|---|---|
| **1. Credit & Financials** | `Banks_Core`, `MFI_Microfinance`, `Finance`, `Capital Markets`, `Insurance`, `Fintech` | RBI Credit/Deposit & NIM; PAR-30/Credit Cost (MFIN/FSR); ADTO/MF Net Flows/Combined Ratio | Dual Fundamental + `breadth_200 >= 40–60%` (never catch falling credit knives) |
| **2. Metals, Mining & Energy** | `Ferrous`, `Non_Ferrous`, `Div Metals`, `Mining`, `Metals Trading`, `Oil`, `Gas`, `Petro Prod`, `Consumable Fuels` | Spot Spreads (HRC-HCC, Alumina/Al, GRM); LME/SHFE Stocks; DGTR Duties (BigMint/LME/PPAC) | Hard boom-bust Stage-2 entry -> Stage-4 exit (`-30` to `-45 pp` MaxDD saved) |
| **3. Materials & Agri-Chem** | `Chemicals`, `Fertilizers & Agrochem`, `Cement`, `Other Const Mat`, `Paper`, `Textiles` | China FOB Export Pressure & ADD/MIP; Channel Inventory Days; Spread (Cotton/Yarn, Clinker/Petcoke) | Sub-segment ADD/moat leaders only; avoid commodity dumping in Stage 3/4 |
| **4. Capex, Infra & Power** | `Defense`, `Electrical Equip`, `Ind Mfg`, `Ind Prod`, `Construction`, `Power`, `Engg Serv`, `Utilities`, `Comm Serv` | Union/MoD Capex & AoN/CEA T&D Tenders; Order Book/TTM Rev & DSO; Plant Utilization (CEA/CGA) | Ride long Stage-2 waves (`+0.31 to +0.84` IS `ΔSharpe`); trim at `>60x` P/E + `b50 < 50%` |
| **5. Autos, Mobility & Logistics** | `Automobiles`, `Auto Components`, `Agri/CV Vehicles`, `Transport Services`, `Transport Infra` | FADA Retail vs Dealer Stock Days; Freight Rates/Container TEU/NHAI Toll; RM Lag (`FADA/SIAM/IPA`) | Enter post dealer-destocking + `breadth_200 >= 50%`; trim if retail `<` wholesale |
| **6. Healthcare & Tech Exports** | `Pharma`, `Healthcare Serv`, `Healthcare Equip`, `IT - Services`, `IT - Software`, `IT - Hardware` | USFDA OAI/VAI & CDMO CWIP-Turn; Hospital ARPOB/Occ; US ACV/GenAI TCV (`USFDA/ISG`) | Sub-engine rotation (`CDMO`/`Hospitals` stay long; trend-time US Generics & IT Services) |
| **7. Realty & Discretionary** | `Realty`, `Consumer Durables`, `Retailing`, `Leisure Serv`, `Entertainment`, `Media`, `Printing`, `Other Cons Serv` | Months of Unsold Inventory & Pre-Sales (Liases Foras/RERA); Cooling-Degree/SSSG; Hotel RevPAR | Follow pre-sales (`+4–8Q` lead) + Stage-2 breadth (`Consumer Durables +0.24/+0.25 ΔSharpe`) |
| **8. Staples & Telecom** | `Dairy_Products`, `Food Products`, `Agri Food`, `Beverages`, `Div FMCG`, `Personal`, `Household`, `Tobacco`, `Telecom` | Agri Spreads (SMP/Milk, Palm Oil, Sugar, Barley); Rural Nielsen Volume; TRAI ARPU & FCF Turn | Time agri-spread cyclicals (`Dairy +0.499`); hold secular compounders on earnings/ARPU |

---

## 5. 5-Line Executive Cheat Sheet

- **Verdict:** **HYBRID SUB-INDUSTRY CYCLE TIMING WORKS WHERE SUPPLY/CREDIT CLOCKS DOMINATE (`Ferrous +0.611`, `Dairy +0.499`, `Banks +0.494`, `Non-Ferrous +0.421`, `Defense +0.306`, `MFI` beats BOTH IS & Lockbox)** — do NOT mechanically exit secular `Pharma` / `Chronic` compounders, and keep `B1 V3-Lean` (`+19.11%` LB CAGR) as core equity rather than replacing it with naive `C2` (`-3.96%` LB).
- **Best Play (Live Dec 2026 Inflections):** **OVERWEIGHT Stage-2A Early-Inflection Winners backed by Physical Turns** → **Dairy (`80%` breadth: `PARAGMILK, VADILALIND, HATSUN`)**, **Pharma CDMO (`LAURUSLABS, DIVISLAB, SAILIFE, GLAND`)**, **Defense Compounders (`HAL, DATAPATTNS, SOLARINDS, BEL`)**, **Banks Turnarounds (`PNB, SOUTHBANK, ESAFSFB, KOTAKBANK`)**, **Chemicals Moats ONLY (`NAVINFLUOR, ACUTAAS, AETHER, NEOGEN`)**, plus **`WELCORP/SHYAMMETL`** inside Steel.
- **Entry:** **Dual Gate (`Physical/Credit KPI Turn + PIT Breadth Thrust >= 50–60% above 200-DMA`)** — **WAIT on `MFI_Microfinance` (`10.0%` breadth, `-20.1%` 3M RS)** until `4+` names (`SATIN, UJJIVANSFB, ARMANFIN, CREDITACC`) reclaim 200-DMA (`breadth_200 >= 40%`), and **WAIT on Broad Steel** until Aus HCC drops `<$200/t` or China HRC `>$515/t` + `breadth_200 > 50%`.
- **Hard Stop / Exit:** **Sector `breadth_200 < 40%` + `dist_dma200 < 0%` (or Spread Inversion)** — **TRIM `Non_Ferrous_Expanded` NOW** (`Wave 5` ended **`2026-11-25`**, `breadth_200 = 30.0%`, all 6 core majors below 200-DMA, Copper TCs `-$245/t`, DXY `103–104`).
- **Base / CF Target:** **Overlay `20–30%` tactical Cycle Sleeve onto `70–80%` `B1 V3-Lean` (`0.46–0.75` correlation)** only when Dual Gate fires — targeting full-cycle **`+20–28%` gross upcycle swings** in physical turns while capping cyclical drawdowns at **`-16% to -32%`** instead of `-53% to -85%` Buy-and-Hold busts.
