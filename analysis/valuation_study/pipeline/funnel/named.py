import pandas as pd, journeys as J
O = J.O
WIN = "TRENT DIXON HAL BEL CDSL POLYCAB KPITTECH PERSISTENT APARINDS BSE COCHINSHIP CGPOWER KEI TATAELXSI DEEPAKNTR SUZLON".split()
LOS = "YESBANK IDEA ZEEL DISHTV PCJEWELLER VAKRANGEE SPICEJET RCOM JPASSOCIATE SUZLON".split()[:7] + ["IBULHSGFIN", "PNBHOUSING", "BAJAJELEC"]
CYC = "TATASTEEL HINDALCO VEDL NMDC SAIL NATIONALUM COALINDIA ONGC SBIN BANKBARODA CANBK HEG GRAPHITE DLF".split()
R, T = J.journeys(set(WIN + LOS + CYC))
grp = {**{s: "Winner" for s in WIN}, **{s: "Loser" for s in LOS}, **{s: "Cyclical" for s in CYC}}
R["grp"] = R.ticker.map(grp)
R.to_csv(f"{O}/named_journeys.csv", index=False); T.to_csv(f"{O}/named_trades.csv", index=False)
pd.set_option("display.width", 250)
short = {k: k.split(":")[0] for k in R.strat.unique()}
R["s"] = R.strat.map(short)
for g in ("Winner", "Cyclical", "Loser"):
    x = R[R.grp == g]
    print(f"\n=== {g}s: CAGR % (max DD %) ===")
    print(x.pivot_table(index="ticker", columns="s", values="cagr").round(0).astype("Int64").to_string())
    print("median CAGR", x.groupby("s").cagr.median().round(1).to_dict())
    print("median maxDD", x.groupby("s").maxdd.median().round(0).to_dict())
missing = set(WIN + LOS + CYC) - set(R.ticker)
print("missing/too short:", missing)
