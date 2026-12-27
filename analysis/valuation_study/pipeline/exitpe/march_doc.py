"""Writes reports/06_time_marches.md and its chart from results/cycles/time_marches.csv. Run from analysis/valuation_study."""
from __future__ import annotations
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
D=pd.read_csv("results/cycles/time_marches.csv",parse_dates=["date"]); BL,OR,INK,MUT="#257de0","#f47230","#191919","#666666"
T=list(dict.fromkeys(D.ticker)); T=[t for t in T if t not in("JINDALSTEL","MUTHOOTFIN")]
fig,ax=plt.subplots(5,3,figsize=(13,15.5),dpi=130); fig.patch.set_facecolor("white")
for a,t in zip(ax.flat,T):
    g=D[D.ticker==t].sort_values("date"); a.plot(g.date,g.price,color=BL,lw=2); q=g[g.fv_base.notna()]; x=q.date+pd.DateOffset(years=1)
    a.vlines(x,q.fv_bear.clip(lower=q.price*.05),q.fv_bull,color=OR,lw=2,alpha=.55); a.scatter(x,q.fv_base,s=46,color=OR,edgecolor="white",lw=1.5,zorder=3)
    a.set_yscale("log"); a.yaxis.set_major_locator(LogLocator(subs=(1,2,5))); a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}")); a.yaxis.set_minor_formatter(NullFormatter())
    a.set_title(f"{t}  ·  {g.cyc.iloc[0]}",loc="left",fontsize=11,color=INK,fontweight="bold"); a.minorticks_off(); a.grid(axis="y",color="#e6e6e6",lw=.8); a.tick_params(colors=MUT,labelsize=8.5,length=0)
    for s in a.spines.values(): s.set_visible(False)
for a in list(ax.flat)[len(T):]: a.set_visible(False)
h=[plt.Line2D([],[],color=BL,lw=2),plt.Line2D([],[],color=OR,marker="o",lw=2,ms=7,markeredgecolor="white")]
fig.legend(h,["Actual price (₹, log scale)","Engine forecast made one year earlier: base (dot), bear to bull (line)"],loc="upper left",ncol=2,frameon=False,fontsize=10.5,bbox_to_anchor=(.03,.967))
fig.suptitle("What the engine said a year earlier, against the price that followed",x=.035,y=.988,ha="left",fontsize=15,fontweight="bold",color=INK); fig.tight_layout(rect=(0,0,1,.95)); fig.savefig("reports/06_time_marches.png")
f=lambda v,n=0: "–" if pd.isna(v) else f"{v:,.{n}f}"; ST={"CLEAN_STAGE2":"Clean Stage 2","HARD_EXIT":"Hard exit","START_v3":"Start","SOFT_TRIM_50%":"Trim"}
NOTE={"HEROMOTOCO":"The engine was closest on its 2017 and 2021 forecasts (6% and 7% off). In March 2025 (not a September row) it used 15.4x and a one-year bull value of ₹4,128; the price reached ₹5,710.",
"BEL":"P/E moved from 14 to 22 while EPS barely rose (2020 to 2021). From the 2020 forecast on, the price passed the bull value every year.",
"HAL":"EPS grew steadily and the P/E went from 11 to 41. The HARD_EXIT reading in 2018 was followed by −27%; those in 2024 and 2025 by only −7% and +11%.",
"TATASTEEL":"The classic cyclical trap: P/E 30 on tiny EPS in 2020 was followed by +251%; P/E 3.3 on record EPS in 2022 was followed by +13%.",
"JINDALSTEL":"Loss-making to 2020, so the engine often had no forecast. The best years started from losses.",
"BALRAMCHIN":"In 2017 the engine used 30x at peak sugar earnings and valued a ₹172 stock at ₹898; it fell 55%. That is the engine's worst single error here.",
"TRIVENI":"Same 2017 error (27.5x). The 2023 EPS includes a large one-off gain, so its 3.8x P/E is not real cheapness.",
"SBIN":"The P/E was useless through the 2017 to 2019 losses. In HARD_EXIT in 2020 and 2021 the stock still returned +101% and +25%.",
"CANBK":"P/B went from 0.3 to 1.1 as return on equity went from negative to 17%.",
"ICICIBANK":"HARD_EXIT in seven of nine Septembers, and the price rose after six of those seven. Until 2022 the engine's book multiple was between a quarter and about 60% of the market's.",
"INDUSINDBK":"A bank where low valuation did not protect: −55% after September 2019 and −48% after September 2024.",
"MUTHOOTFIN":"The best-behaved lender: values were close to price in most years.",
"CREDITACC":"Microfinance earnings swing hard: EPS 91, then 33 a year later. P/E was lowest (about 10, in December 2024 to March 2025) just before the drop.",
"HINDALCO":"P/E 30 on falling EPS in 2021, 7 on record EPS in 2022."}
NOTE["BAJFINANCE"]="The engine valued it at roughly a quarter to two fifths of its price until 2020 and the price kept rising. From 2021 to 2024 the price went nowhere while EPS tripled, so the P/E fell from 103 to 31."
L=["# Time marches: price, earnings, P/E, sector state and the engine, side by side","",
"One row per September for 15 stocks: Hero, plus examples from each cycle. Quarterly rows are in `../results/cycles/time_marches.csv`. The stocks were picked as well-known examples, so they illustrate the cycles; they are not evidence that a rule works.","",
"![Engine forecasts against actual prices](06_time_marches.png)","",
"**How to read the tables.** Price, EPS, P/E, P/B, ROE and sector state are what was known that September, adjusted for later splits. EPS is the latest published annual figure, so it changes once a year. The engine columns are its one-year forecast made that day. For lenders the engine multiple is on book value (P/B); for some asset-heavy names it is on operating profit. The last two columns are what happened a year later. A dash means the engine gave no valid forecast or the year is not over.",""]
for t in dict.fromkeys(D.ticker):
    g=D[(D.ticker==t)&(D.date.dt.month==9)].sort_values("date"); L+=[f"## {t} ({g.cyc.iloc[0]})","",NOTE.get(t,""),"","| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |","|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples(): L.append(f"| {r.date.year} | {f(r.price)} | {f(r.eps,1)} | {f(r.pe,1)} | {f(r.pb,1)} | {f(r.roe*100)} | {ST.get(r.state,'–')} | {f(r.m_base,1)} | {f(r.fv_base)} | {f(r.fv_bull)} | {f(r.f_price)} | {'–' if pd.isna(r.ret1y) else f'{r.ret1y:+.0f}%'} |")
    L.append("")
open("reports/06_time_marches.md","w").write("\n".join(L))
