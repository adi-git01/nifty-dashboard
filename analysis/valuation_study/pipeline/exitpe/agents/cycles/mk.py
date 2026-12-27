from lib import *
m=feats(march()); s=open("results.md").read().split("## 2.")[0].rstrip(); F=lambda n:open(n).read()
o=[s,"""

Notes on the list: it was written before any score. The first data file was then found faulty (book value spikes, results dated too early in Jun-2020 and Jun-2021). First-version scores had been seen by then and were discarded; the list and definitions did not change. Eight tilts (B1-U1) were tried, each once per panel, plus three centres (A0-A2): 11 approaches.
MFI/small finance has under 5 companies per date, so B1/B2 leave it unchanged there.

## 2. Verdict
No cycle rule passed the adoption test. Frozen rule: keep today's multiple (fv = E_base x m0 + K), with a band width of its own for cycle groups. This rule itself does NOT beat price unchanged at 1 year (typical miss 41.7% vs 38.1%, better on 2 of 6 dates).
Independent evidence: 6 yearly start dates and 20 overlapping quarterly dates, but about one market top (Dec-2017) and one market bottom (Jun-2020). P/B lows fell in Jun-2020 in all 8 groups, so the groups are not 8 separate cycles.

## 3. Held-out scores, quarterly panel (1,246 rows, 90 companies, 20 dates)
miss/bias in %, miss_exmkt = after removing that date's median stock. dates_won/lost are against A0.
```""",F("o_fit.txt"),"```\n## 4. Held-out scores, engine panel, 1 year (324 rows, 84 companies, 6 dates)\n```",F("o_eng.txt"),"```\n## 5. Lead and lag\n```",F("o_lead.txt"),F("o_lead2.txt"),"```\n## 6. Frozen formula check and band\n```",F("o_check.txt"),F("o_band.txt"),"```\n## 7. Time march, group medians (stock-level rows in march_stocks.csv)\nf_ret and mkt are one-year-ahead log returns; f_eps_x = next year's EPS / this year's where positive. State is the most common one in the group."]
for g in G:
    x=m[m.cyc==g].copy(); x["f_eps_x"]=(x.f_eps/x.eps).where(x.eps>0)
    a=x.groupby("date").agg(n=("price","size"),pe=("pe","median"),pb=("pb","median"),pe_avg=("pe_avg","median"),roe=("roe","median"),state=("state",lambda s:s.mode().iat[0] if s.notna().any() else "-"),f_ret=("f_ret","median"),mkt=("mkt_f_ret","first"),f_eps_x=("f_eps_x","median")).round(2); a.index=a.index.strftime("%Y-%m")
    o.append(f"### {g}\n```\n{a.to_string()}\n```")
open("results.md","w").write("\n".join(o)+"\n")
