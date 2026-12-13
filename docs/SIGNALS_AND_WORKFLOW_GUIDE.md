# Plain-English Guide to Signals, Pattern Lab, Winner Radar & Shadow Mode

This quick handbook explains **every new signal and tool** in the Nifty Dashboard in plain English (zero jargon) so you can use them confidently every day.

---

## 1. Pattern Lab (`Analysis Lab → 🧬 Pattern Lab` & MCP `get_pattern_analogs`)

**Does it need AI / an LLM?**
- **No!** All math runs 100% deterministically in Python inside the dashboard (instant, free, repeatable).
- **Optional LLM layer:** Whenever you want an AI (Antigravity, Gemini, Claude) to write a plain-English trade plan for any stock, it calls our MCP tool `get_pattern_analogs` (or `/stock-pattern-analysis <TICKER>`) so it uses these exact verified numbers instead of guessing.

**Plain-English Glossary (No More Jargon!):**
- **Price-Only Analog:** Looking *only* at the chart shape (e.g., "the stock dipped 5% below its 50-day average") while ignoring whether profits are growing or big funds are buying.
- **This Stock's Own Past (*Own-Stock Twins*):** Looking back at **this same company's own history** — *"The last 8 times TDPOWERSYS itself had a chart like today, what happened over the next 3 months?"* Great for older stocks, risky for newly listed stocks (`MANORAMA`) or right after a massive 10× re-rating.
- **Peer Stocks in the Same Setup (*Cross-Sectional Twins*):** Looking across **20–30 OTHER NSE stocks** (same industry first) that were in the exact same chart setup in the past — *"When 25 other stocks looked like MANORAMA does today, how many went up vs. crashed?"* Fixes the small-sample trap for young listings!
- **Flows:** Checking *who* is actually buying behind the price:
  - **FII + DII Shareholding:** Did foreign & domestic institutions buy or sell last quarter?
  - **Real NSE Delivery %:** Are investors taking shares home to their demat account, or is it just intraday gambling?
  - **Retail Crowd Warning:** Did the number of small retail shareholders suddenly jump `≥ 15%` in one quarter? (Often a late-stage crowding sign.)

---

## 2. Winner Archetype Radar (`Trend Scanner → 🎯 Winner Radar` & MCP `get_winner_radar`)

Spotting big winners **weeks before traditional breakouts**, plus an automatic **Self-Learning Ledger** (`data/winner_archetype_log.csv` graded nightly in **🧪 Signal Lab** at `5 / 21 / 63 / 126` sessions):

| Signal | Plain-English Meaning | Why It Works (10Y NSE Proof) |
| --- | --- | --- |
| **🌀 Tight Spring Coil (`VolComp`)** | Daily price swings quietly shrink (`20d range ≤ 85% of 63d range`) while the stock holds within 15% of its 52-week high above the 100-DMA. | Spots institutional coiling **~2 months before VCP**. Lowest crash risk in our 10-year study (**20.6%** crash rate, `+7.3%` median 6m). |
| **🌅 First Leader in Sleeping Sector (`Dormant_Leader`)** | The `#1` or `#2` strongest stock (`3M RS > 0`, above 50-DMA) inside an industry where most peers are still asleep (`sector breadth < 45%`). | Catches sector waves (Chemicals, Metals, Oil, Defence) **weeks before the whole sector wakes up**. |
| **🚀 Big Delivery Jump (`Ignition_Thrust`)** | Sharp up-move (`+4%` in 1 day or `+6%` in 3 days) on `≥ 2×` normal volume AND strong real **NSE Delivery %** (`≥ 45%` or `≥ 1.35×` 20d norm). | Separates genuine institutional accumulation from intraday operator spikes. |
| **📈 6M RS New High (`RS_126H`)** | The stock's strength line vs Nifty 50 hits a 6-month high. | Relative strength often breaks out *before* the price breaks out. |
| **⚡ Quarterly Earnings Jump (`+48d` PIT)** | Latest quarterly Sales `≥ +15%` YoY, Profit `≥ +20%` YoY, steady/rising OPM (strict 48-day reporting lag). | **#1 portfolio booster** in our 3-year backtest (**25.2% Net CAGR**, 1.87 Calmar). |
| **🧱 OPM Trough / 🏭 CWIP Capex Jump (`+92d` PIT)** | Operating margin jumped `≥ +2 pp` YoY OR big new plant capex (`CWIP ≥ 20%` of fixed assets) without hurting ROCE. | **#1 portfolio booster** in our 10-year backtest (**20.8% Net CAGR**, `+2.2%` in tough 2025–26). |
| **🏦 Bank / NBFC Native Check** | Low/improving Gross NPA (`≤ 3.5%`), Profit `≥ +15%` YoY, ROE `≥ 12%`. | Built specifically for lenders where OPM/CWIP don't apply. |
| **🚨 Parabolic Climax Warning** | Stock is stretched `≥ 50%` above 200-DMA with a high-volume squat bar or `≥ 25%` over 50-DMA. | **Highest crash risk (42.9% drop ≥15% in 3 months)** — never chase fresh buys here. |

---

## 3. Sector-Adaptive Exit Watch (Discretionary Only — Frozen Books Untouched!)

Our 10.3-year multi-book backtest proved that adding extra DMA stops **hurts** ranked model portfolios (`V3-Lean` lost `-3.4` to `-4.0 pp/yr`!). Therefore:
- **Frozen Model Books (`G4c`, `TF-MaxAlpha`, `V3-Lean`, `V3-Cycle`, `OptComp-V22 / DNA3`)** stay **100% untouched**.
- For your **own discretionary holdings** (where there is no automatic rank-54 rotation):
  - **Cyclical / Capex Wave** (Metals, Chemicals, Oil, Defence, Power, Capital Goods): watch **5 consecutive closes below the 100-DMA**.
  - **Structural Compounder** (FMCG, Tech, Pharma, Consumer): watch **3 consecutive closes below the 200-DMA**.
  - **🛡️ Disaster-Only GTT (`Portfolio Manager → Orders`):** Places a wide crash stop at `min(-12%, 200-DMA - 1%)` so overnight crashes are capped *without* getting shaken out by normal 3–6% dips below the 50-DMA.

---

## 4. `Workflow-v3-NextGen` Shadow Book (`Trend Scanner → TF-MaxAlpha → 🧪 NextGen Shadow`)

- Runs `G4c V3-Cycle Shielded` **plus** our proven **Quarterly EI (`+48d`) + OPM Trough + CWIP Capex + Bank Native** ranking boosts in **paper/shadow mode**.
- Tracked daily alongside frozen `G4c` for an 8–12 week live test before deciding whether to promote it.

---

## 5. 15 Fixed Journal Reason Codes (`Portfolio Manager → Journal`)

Tag every discretionary trade with one of these 15 codes so `Journal → What worked` & `get_journal_insights` pinpoint exactly where you make or leak money:
- **Entries & Adds:** `S1_STARTER` (initial buy), `A1_CONFIRMED` (add after breakout holds in profit), `A2_PYRAMID` (add on healthy pullback above cost), `REENTRY_POST_CD` (fresh trigger after cooldown).
- **Clean Exits:** `X_THESIS` (falsifiable business thesis broke), `X_RISK_STOP` (hard stop hit), `X_RISK_100D` (5d < 100-DMA cyclical exit), `X_RISK_200D` (3d < 200-DMA compounder exit), `X_SECTOR_HARD` (sector flipped to `HARD_EXIT`), `X_TIME_DEAD` (dead money timeout).
- **Trims:** `T_PROFIT_2R` (partial profit lock), `T_CLIMAX_TRIM` (trimmed on Climax warning), `SECTOR_TRIM_50` (sector flipped to `SOFT_TRIM_50%`).
- **Mistake Audit:** `ERR_CHASE_FOMO` (chased extended/climax stock), `ERR_AVG_DOWN` (averaged down below cost — banned!).
