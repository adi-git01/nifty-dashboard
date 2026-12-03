import os
import pandas as pd

STORE = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\sub_industry_pit_store"
sc = pd.read_csv(os.path.join(STORE, "all_62_subindustries_v3_scorecard.csv"))
tl = pd.read_csv(os.path.join(STORE, "v3a_chronological_trade_ledger_2017_2026.csv"))
yr = pd.read_csv(os.path.join(STORE, "v3_year_by_year_attribution_2017_2026.csv"))


def f3(c, s, d):
    if pd.isna(c):
        return "—"
    return f"{c:+.1f}% / {s:.2f} / {d:.1f}%"


def f4(c, s, d, cal):
    if pd.isna(c):
        return "—"
    return f"{c:+.1f}% / {s:.2f} / {d:.1f}% / {cal:.2f}"


lines = []
lines.append("# All-Sub-Industry V3.0 Cycle Timing Master Audit & Period-by-Period Playbook (`2017–2026`)")
lines.append("")
lines.append("> [!IMPORTANT]")
lines.append("> **Scope & Headline Finding Across ALL `62` NSE Sub-Industries (`54` Live Dashboard Buckets + `8` Tactical/Extra Buckets):**")
lines.append("> - Across all **`51` liquid sub-industries** (`>= 48` months with `n_liq >= 4`), standalone **V3.0 Cycle Timing** (`START v3` 3M latch + `CLEAN STAGE-2` = `100%`, `SOFT_TRIM_50%` = `50%`, `HARD_EXIT` = `0%` in `6%` T-Bill cash) beats Buy-and-Hold 10Y Sharpe in **`34 / 51` (`66.7%`)** buckets, beats 10Y Calmar in **`39 / 51` (`76.5%`)** buckets, and slashes median 10-year MaxDD by **`+30.9 pp`** (`-55.9%` B&H → **`-21.4%`** V3.0) while staying invested only `~53%` of the time.")
lines.append("> - At the **portfolio level** (`V3_A` All-8 Sectors + frozen `V3-Lean` stocks), the system delivered **zero blowup years across an entire decade (`2017–2026`)**: `2018` IL&FS Crash (`-2.6% / +1.2%` vs Nifty 500 `-10.2%`), `2020` COVID (`+51.1% / +60.0%`), `2022` Rate-Hike Bear (`+1.1% / +7.8%` vs `-3.4%`), `2023` Bull (`+89.0% / +76.7%`), `2025` Washout (`+29.6% / +24.1%` vs `+6.8%`), and `2026` YTD (`+16.7% / +23.7%` vs `-1.3%`).")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 1. Year-by-Year Return & Regime Attribution (`2017–2026`, Net of Costs)")
lines.append("")
lines.append("| Year | Months | Nifty 500 TRI | `V3_A` Sector | `V3_A + V3-Lean S3`<br>*(~15 Stks)* | `V3_A + Pooled S6`<br>*(~15 Stks)* | `V3_E + V3-Lean S4`<br>*(~23 Stks)* | Avg Eq% | Dominant Regime | Biggest `V3_A` Sub-Industry Entries |")
lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |")
for _, r in yr.iterrows():
    lines.append(
        f"| **{int(r['Year'])}** | {int(r['Months'])} | `{r['N500%']:+.1f}%` | **{r['V3A_Sec%']:+.1f}%** | **{r['V3A_S3_Stk%']:+.1f}%** | **{r['V3A_S6_Pool%']:+.1f}%** | **{r['V3E_S4_Stk%']:+.1f}%** | {int(r['AvgEq%'])}% | `{r['MainRegime']}` | {r['Top_V3A_Entries']} |"
    )

lines.append("")
lines.append("---")
lines.append("")
lines.append("## 2. Complete All-62 Sub-Industry V3.0 Scorecard (`2024–26`, `2017–19`, `2021–23`, `ALL 10Y`)")
lines.append("")
lines.append("*(Standalone V3.0 timing per sub-industry net of `0.10%*w + 0.30%*TO` monthly cost, `6%` T-Bill when exited. Buckets marked `*` are tactical splits or extra NSE buckets outside the raw 54-row `sub_industry_rotation.csv` table; `Banks_Core` represents `Banks` minus 3 SFBs moved to `MFI_Microfinance`. Full CSV: [all_62_subindustries_v3_scorecard.csv](file:///C:/Users/adity/.gemini/antigravity/brain/40c6abb7-9cd2-4dc5-b585-90209394eacd/scratch/sub_industry_pit_store/all_62_subindustries_v3_scorecard.csv).)*")
lines.append("")

tier_defs = [
    ("T1_PROVEN_CYCLE_TIMER", "Tier 1 — Proven Cycle Timers (`32` Sub-Industries: Strictly Trade V3.0 Entry/Exit Cycles)"),
    ("T2_CRASH_SHIELD_HYBRID", "Tier 2 — Crash-Shield Hybrids (`9` Sub-Industries: Use V3.0 as Tail-Risk Exit Shield + V3-Lean Stocks Inside)"),
    ("T3_SECULAR_OR_ANTI_TIMING", "Tier 3 — Secular Compounders / Anti-Timing / Fundamental-Gate Required (`10` Sub-Industries: Do NOT Mechanically Exit to Cash)"),
    ("T4_THIN_OR_NEW", "Tier 4 — Thin Liquidity or Newly Emerged (`11` Sub-Industries, `<48` months with `n>=4`: Expand Bucket or Fallback to Parent Family)"),
]
for tkey, ttitle in tier_defs:
    sub = sc[sc["tier"] == tkey].copy()
    lines.append(f"### {ttitle}")
    lines.append("")
    lines.append("| Sub-Industry | `2024–2026` (Chop/Wash)<br>V3 `CAGR / Sh / DD` | `2017–2019` (IL&FS Bear)<br>V3 `CAGR / Sh / DD` | `2021–2023` (Capex Bull)<br>V3 `CAGR / Sh / DD` | **ALL 10Y (`2017–2026`)**<br>V3 `CAGR / Sh / DD / Cal` | 10Y B&H<br>`CAGR / Sh / DD` | `ΔSh` / `DD Saved` | `%In` / `#Cyc` / `Win%` | Live `2026-12-02` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for _, r in sub.iterrows():
        s_name = r["sub_industry"] + (" *" if not r["in_dash54"] else "")
        dsh = f"{r['dSh_10Y']:+.2f}" if pd.notna(r["dSh_10Y"]) else "—"
        dds = f"{r['dd_saved_10Y']:+.1f}pp" if pd.notna(r["dd_saved_10Y"]) else "—"
        wr = f"{int(r['win_rate%'])}%" if pd.notna(r["win_rate%"]) else "—"
        lines.append(
            f"| **{s_name}** | {f3(r['v3_cagr_24_26'], r['v3_sh_24_26'], r['v3_dd_24_26'])} | "
            f"{f3(r['v3_cagr_17_19'], r['v3_sh_17_19'], r['v3_dd_17_19'])} | "
            f"{f3(r['v3_cagr_21_23'], r['v3_sh_21_23'], r['v3_dd_21_23'])} | "
            f"**{f4(r['v3_cagr_10Y'], r['v3_sh_10Y'], r['v3_dd_10Y'], r['v3_cal_10Y'])}** | "
            f"{f3(r['bh_cagr_10Y'], r['bh_sh_10Y'], r['bh_dd_10Y'])} | "
            f"`{dsh}` / `{dds}` | {int(r['pct_in'])}% / {int(r['n_cycles'])} / {wr} | `{r['live_v3_state']}` |"
        )
    lines.append("")

lines.append("---")
lines.append("")
lines.append("## 3. Period-by-Period Playbook: Which Sub-Industries to Invest In, When to Enter, When to Exit & Returns")
lines.append("")
lines.append("*(Extracted verbatim from frozen `V3_A` portfolio + `V3-Lean Top-3/Hold-6` real stock execution. Full 230-trade CSV: [v3a_chronological_trade_ledger_2017_2026.csv](file:///C:/Users/adity/.gemini/antigravity/brain/40c6abb7-9cd2-4dc5-b585-90209394eacd/scratch/sub_industry_pit_store/v3a_chronological_trade_ledger_2017_2026.csv) and `V3_E` ledger: [v3e_chronological_trade_ledger_2017_2026.csv](file:///C:/Users/adity/.gemini/antigravity/brain/40c6abb7-9cd2-4dc5-b585-90209394eacd/scratch/sub_industry_pit_store/v3e_chronological_trade_ledger_2017_2026.csv).)*")
lines.append("")

per_defs = [
    ("2017-2019", "Period 1 — `2017–2019` (Narrow Bull + IL&FS Bear: `66` total trades, `53.0%` win, `+3.2%` mean sector / `+4.1%` mean stock; `38–41%` avg equity in 2018–19)"),
    ("2020", "Period 2 — `2020` (COVID Crash Exits & V-Recovery Captures: `32` total trades, `75.0%` win, `+14.8%` mean sector / `+15.4%` mean stock)"),
    ("2021-2023", "Period 3 — `2021–2023` (Post-COVID Capex & PSU Bull: `62` total trades, `67.7%` win, `+12.3%` mean sector / `+11.6%` mean stock)"),
    ("2024-2026", "Period 4 — `2024–2026` (Choppy High-Rate + Feb 25 & Mar 26 Washouts: `70` total trades, `57.1%` win, `65.7%` beat Nifty 500, `+5.3%` mean sector / `+4.9%` mean stock)"),
]
for per, ptitle in per_defs:
    pt = tl[tl["period"] == per].copy()
    if per == "2024-2026":
        sel = pt[(pt["hold_mo"] >= 2) | (pt["sec_ret%"].abs() >= 12) | (pt["exit_reason"] == "ACTIVE_HOLD")]
    elif per == "2020":
        sel = pt[(pt["hold_mo"] >= 2) | (pt["sec_ret%"].abs() >= 15)]
    else:
        sel = pt[(pt["hold_mo"] >= 3) | (pt["sec_ret%"] >= 18) | (pt["sec_ret%"] <= -12)]
    lines.append(f"### {ptitle}")
    lines.append("")
    lines.append("| Entry | Exit | Hold | Sub-Industry | Entry Trigger | Exit Trigger | Sector Ret | vs N500 | `V3-Lean` Top-3 Ret | Top Stocks Held |")
    lines.append("| :---: | :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |")
    for _, r in sel.iterrows():
        lines.append(
            f"| `{r['entry_date']}` | `{r['exit_date']}` | {int(r['hold_mo'])}m | **{r['sub_industry']}** | "
            f"`{r['entry_trigger']}` | `{r['exit_reason']}` | **{r['sec_ret%']:+.1f}%** | {r['sec_excess%']:+.1f}% | "
            f"**{r['v3lean_stk_ret%']:+.1f}%** | `{r['top_stocks']}` |"
        )
    lines.append("")

lines.append("---")
lines.append("")
lines.append("## 4. Forensic Audit: What's Missing Across All 54 Dashboard Sub-Industries?")
lines.append("")
lines.append("Auditing all 62 buckets and all 230 chronological trades exposed **5 concrete structural gaps** that must be fixed before/during dashboard integration:")
lines.append("")
lines.append("1. **Duplicate Overlapping Buckets Eating 2 of 5 Slots (Immediate Hygiene Bug):**")
lines.append("   - In our 10-year replay, `V3_A` simultaneously held **both `Aerospace & Defense` and `Defense_Expanded`** (e.g., `2020-05` & `2024-05`, identical top stocks `BEL, HAL, BDL/COCHINSHIP`), and **both `Non - Ferrous Metals` and `Non_Ferrous_Expanded`** (`2025-09`).")
lines.append("   - **Fix:** Enforce a **mutually exclusive 56-bucket canonical universe** in production — replace raw `Aerospace & Defense` with `Defense_Expanded`, replace thin raw `Non - Ferrous Metals` (`n>=4` in only `14/117` months!) with `Non_Ferrous_Expanded`, split raw `Banks` cleanly into `Banks_Core` + `MFI_Microfinance`, and carve `Dairy_Products` cleanly out of `Food Products`.")
lines.append("2. **`11` Thin / Newly-Emerged Dashboard Buckets & `UNIVERSE_DROP` Forced Exits (`T4_THIN_OR_NEW`):**")
lines.append("   - `11` buckets (`Other Utilities`, `Printing & Publication`, raw `Non - Ferrous Metals`, `IT - Hardware`, `Healthcare Equipment`, `Minerals & Mining`, `Consumable Fuels`, `Cigarettes`, `Household Products`, `Metals Trading`, `Engineering Services`) had `n_liq >= 4` in fewer than `48/117` months. Even `Dairy_Products` and `Agri/Commercial Vehicles` suffered forced `UNIVERSE_DROP` exits when `n_liq` dipped from `4 → 3`.")
lines.append("   - **Fix:** Add **liquidity-count hysteresis (`Enter n_liq >= 4, Hold while n_liq >= 3`)**, and map permanently thin (`< 3` liquid stocks) buckets to their **parent Value-Chain Family** for breadth timing + stock-level `V3-Lean` only.")
lines.append("3. **`8` High-Dispersion \"Mega-Buckets\" Mixing Multiple Opposing Cycles Inside One NSE Label:**")
lines.append("   - Empirical `2021–2026` intra-bucket 6M return IQR proves several NSE labels are too coarse: **`Industrial Manufacturing` (`43.1%` IQR, `40.5` stocks)**, **`Industrial Products` (`41.1%`, `38.5`)**, **`Consumer Durables` (`40.6%`, `47.5`)**, **`Electrical Equipment` (`35.7%`, `38.0`)**, **`Construction` (`34.1%`)**, **`Power` (`33.3%`)**, **`Textiles` (`33.1%`)**, **`Auto Components` (`33.0%`)**, **`Retailing` (`32.3%`)**, **`Chemicals` (`30.5%`)**, and **`Finance` (`30.1%`, `54` stocks)**.")
lines.append("   - *Proof:* Between May–Dec 2026, `Auto Components` index was `+5.0%` while `V3-Lean` stocks (`SANSERA, SONACOMS, MENONBE`) returned **`+20.0%`**; `Automobiles` index was `-1.8%` while `V3-Lean` (`ATHERENERG, BAJAJ-AUTO, TVSMOTOR`) returned **`+21.1%`**. Pairing `V3_A` with `V3-Lean` already solves most of this automatically — and the highest-ROI future taxonomy splits are: **`PSU vs Private Banks`**, **`EMS / Electronics` (out of Consumer Durables/Ind Products)**, **`HFC / Gold NBFC` (out of Finance)**, and **`Shipyards vs Defense Electronics` (out of Defense)**.")
lines.append("4. **`10` Anti-Timing / Secular Compounder Buckets (`T3_SECULAR_OR_ANTI_TIMING`):**")
lines.append("   - **`Healthcare Services` (`B&H 20.5% / 0.68 Sh` vs `V3 12.6% / 0.41 Sh`)**, **`Capital Markets` (`24.1% / 0.70` vs `17.1% / 0.55`)**, **`Food Products` (`14.6%` vs `5.1%`, `18` whipsaw cycles)**, **`Diversified FMCG`**, and **`Retailing`** lose return when mechanically exited on shallow dips — hold top `V3-Lean` secular leaders on pullbacks instead of going to cash.")
lines.append("   - **`MFI_Microfinance`** (`13` whipsaw cycles, `23%` win rate, `-2.0%` V3 CAGR vs `+3.8%` B&H) proves price-only timing fails on credit-bust dead cats — **MFI strictly requires the MFIN `PAR 31–90 <= 1.0%` fundamental gate + `breadth_200 >= 40%`**.")
lines.append("5. **Missing Pillar-5 Physical Leading KPIs Beyond the Starter 8:**")
lines.append("   - Our live Yahoo Finance cache (`16` series) covers global metals, oil, biotech, defense, semis, China, and dairy spreads — leaving **8 major domestic NSE cycles** without automated leading KPIs yet: **`Capital Markets`** (NSE cash ADTO + AMFI SIP flows), **`Power`** (IEX DAM tariff + CEA PLF), **`Realty`** (RBI policy rate + Top-7 unsold inventory months), **`Autos / Auto Comp`** (FADA retail vs wholesale dealer inventory days), **`Cement`** (pan-India bag price − petcoke spread), **`Hospitals`** (ARPOB & occupancy), **`Textiles`** (cotton-yarn spread + US apparel imports), and **`Telecom`** (TRAI ARPU).")
lines.append("")

with open(os.path.join(STORE, "_all62_report_body.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Built _all62_report_body.md cleanly ({len(lines)} lines)")
