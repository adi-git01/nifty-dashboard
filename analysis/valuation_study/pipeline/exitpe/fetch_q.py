"""Original quarterly results as filed on NSE (first filing per quarter, with publication time)."""
import json,re,os,time,threading,urllib.request,urllib.parse,http.cookiejar,sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
D="/tmp/valstudy/exitpe/data"; UA={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126 Safari/537.36"}
P=pd.read_parquet("/tmp/valstudy/valbt/data/preds.parquet",columns=["ticker"]); T=sorted(P.ticker.unique())
W="https://www.nseindia.in"; REF=W+"/companies-listing/corporate-filings-financial-results"
cj=http.cookiejar.CookieJar(); op=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj)); lk=threading.Lock()
def warm(): op.open(urllib.request.Request(REF,headers=UA),timeout=30).read()
LF=f"{D}/lists.jsonl"; done=set()
if os.path.exists(LF): done={json.loads(l)["t"] for l in open(LF)}
nf=0
if sys.argv[1]=="lists": warm()
def lst(t):
    global nf
    for k in range(4):
        try:
            b=op.open(urllib.request.Request(f"{W}/api/corporates-financial-results?index=equities&symbol={urllib.parse.quote(t,safe='')}&period=Quarterly",headers={**UA,"Referer":REF}),timeout=30).read(); d=json.loads(b); d=d if isinstance(d,list) else d.get("data",[])
            z=[{k:x.get(k) for k in("toDate","fromDate","broadCastDate","filingDate","consolidated","bank","audited","cumulative","xbrl")} for x in d if (x.get("xbrl") or "-")[-1]!="-"]
            with lk: open(LF,"a").write(json.dumps(dict(t=t,x=z))+"\n")
            time.sleep(.5); return
        except Exception as e:
            time.sleep(3*(k+1))
            with lk:
                if k==1:
                    try: warm()
                    except Exception: pass
    nf+=1
MODE=sys.argv[1]
if MODE=="lists":
    with ThreadPoolExecutor(4) as ex: list(ex.map(lst,[t for t in T if t not in done]))
    print("lists done, failed",nf,time.ctime(),flush=True); open(f"{D}/LISTS_DONE","w").write("1"); sys.exit()
G=re.compile(r"<[\w\-]+:(\w+)\s[^>]*contextRef=\"OneD\"[^>]*>([^<]{1,40})<")
KEEP={"ProfitLossForPeriod":"np_all","ProfitLossForThePeriod":"np_all2","ProfitOrLossAttributableToOwnersOfParent":"np_own","ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates":"np_bank","NetProfitLossForThePeriod":"np_bank2","BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations":"eps","BasicEarningsPerShareAfterExtraordinaryItems":"eps_b","BasicEarningsPerShareBeforeExtraordinaryItems":"eps_b2","RevenueFromOperations":"rev","InterestEarned":"int_earned","Income":"income","ProfitBeforeTax":"pbt","ExceptionalItemsBeforeTax":"exc","ExceptionalItems":"exc_b","OtherIncome":"oi","FinanceCosts":"fin","DepreciationDepletionAndAmortisationExpense":"dep","TaxExpense":"tax","PaidUpValueOfEquityShareCapital":"cap","FaceValueOfEquityShareCapital":"fv","ProfitBeforeExceptionalItemsAndTax":"pbe"}
RF=f"{D}/rows.jsonl"; seen=set()
if os.path.exists(RF): seen={json.loads(l)["u"] for l in open(RF)}
n=[0,0]
def one(j):
    t,x=j; u=x["xbrl"]
    for k in range(3):
        try:
            s=urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=40).read().decode("utf8","replace"); o=dict(t=t,u=u,to=x["toDate"],fr=x["fromDate"],bt=str(x["bt"]),c=bool(x["c"]),bank=x["bank"],aud=x["audited"])
            for a,v in G.findall(s):
                if a in KEEP and KEEP[a] not in o: o[KEEP[a]]=v
            with lk:
                open(RF,"a").write(json.dumps(o)+"\n"); n[0]+=1
                if n[0]%2000==0: print(n,time.ctime(),flush=True)
            return
        except Exception as e:
            if "404" in str(e): break
            time.sleep(4*(k+1))
    n[1]+=1
while True:
    fin=os.path.exists(f"{D}/LISTS_DONE")
    jobs=[]
    for l in open(LF):
        r=json.loads(l); z=[x for x in r["x"] if x["toDate"] and x["broadCastDate"]]
        for x in z: x["c"]=not str(x["consolidated"]).lower().startswith("non"); x["bt"]=pd.to_datetime(x["broadCastDate"],format="%d-%b-%Y %H:%M:%S",errors="coerce")
        s=pd.DataFrame(z)
        if s.empty: continue
        s=s.sort_values("bt").drop_duplicates(["toDate","c"]); hc=set(s[s.c].toDate)
        s=s[s.c|~s.toDate.isin(hc)]                 # consolidated where filed, else standalone
        if s.c.mean()<.999 and s.c.any():           # keep standalone too when consolidated starts late, so a company can stay on one basis
            s=pd.concat([s,pd.DataFrame(z).sort_values("bt").drop_duplicates(["toDate","c"]).query("not c")]).drop_duplicates(["toDate","c"])
        for x in s.to_dict("records"): jobs.append((r["t"],x))
    jobs=[j for j in jobs if j[1]["xbrl"] not in seen]; seen|={j[1]["xbrl"] for j in jobs}
    print("batch",len(jobs),n,time.ctime(),flush=True)
    with ThreadPoolExecutor(10) as ex: list(ex.map(one,jobs))
    if fin: break
    time.sleep(5)
print("DONE",n,time.ctime(),flush=True)
