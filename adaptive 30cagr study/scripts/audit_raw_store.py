import os, glob, importlib
import pandas as pd

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
NSE11 = os.path.join(BRAIN, "scratch", "multi_regime_10y", "nse_11y", "data", "nse")

print("=== AVAILABLE PACKAGES ===")
for pkg in ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "numba", "lightgbm", "xgboost"]:
    try:
        m = importlib.import_module(pkg)
        print(f"  {pkg:14s}: {getattr(m, '__version__', 'ok')}")
    except Exception:
        print(f"  {pkg:14s}: NOT installed")

print("\n=== 11Y NSE STORE CHECK ===")
pfiles = sorted(glob.glob(os.path.join(NSE11, "prices", "*.parquet")))
ifiles = sorted(glob.glob(os.path.join(NSE11, "indices", "*.parquet")))
print(f"Price parquets: {len(pfiles)} ({os.path.basename(pfiles[0])} .. {os.path.basename(pfiles[-1])})")
print(f"Index parquets: {len(ifiles)} ({os.path.basename(ifiles[0])} .. {os.path.basename(ifiles[-1])})")
df_sample = pd.read_parquet(pfiles[0])
df_last = pd.read_parquet(pfiles[-1])
print("Price cols:", list(df_sample.columns))
print("First date:", df_sample["date"].min(), "Last date:", df_last["date"].max())

etfs = ["GOLDBEES", "LIQUIDBEES", "NIFTYBEES", "JUNIORBEES", "GILT5YBEES", "MON100", "SILVERBEES"]
etf_counts = {e: [0, None, None] for e in etfs}
for pf in pfiles:
    d = pd.read_parquet(pf, columns=["date", "symbol", "close"])
    sub = d[d["symbol"].isin(etfs)]
    for sym, grp in sub.groupby("symbol"):
        etf_counts[sym][0] += len(grp)
        dmin, dmax = str(grp["date"].min())[:10], str(grp["date"].max())[:10]
        if etf_counts[sym][1] is None or dmin < etf_counts[sym][1]: etf_counts[sym][1] = dmin
        if etf_counts[sym][2] is None or dmax > etf_counts[sym][2]: etf_counts[sym][2] = dmax
print("\n=== DEFENSIVE ETF COVERAGE IN 11Y STORE ===")
for k, v in etf_counts.items():
    print(f"  {k:12s}: {v[0]:4d} bars ({v[1]} .. {v[2]})")

print("\n=== INDEX & VIX COVERAGE SAMPLE ===")
for ip in [ifiles[0], ifiles[len(ifiles)//2], ifiles[-1]]:
    ix = pd.read_parquet(ip, columns=["date", "index"])
    vix = ix[ix["index"].astype(str).str.lower().str.contains("vix")]
    n500 = ix[ix["index"].astype(str).str.lower().isin(["nifty 500", "cnx 500"])]
    print(f"  {os.path.basename(ip):16s}: {ix['index'].nunique():3d} indices | VIX rows={len(vix):4d} | N500 rows={len(n500):4d}")

print("\n=== DELIVERY COVERAGE SAMPLE ===")
for pf in [pfiles[0], pfiles[24], pfiles[60], pfiles[-1]]:
    d = pd.read_parquet(pf)
    dcol = [c for c in d.columns if "deliv" in c.lower()]
    nn = d[dcol[0]].notna().mean() * 100 if dcol else 0
    print(f"  {os.path.basename(pf):16s}: rows={len(d):6d}, deliv_cols={dcol}, non-null={nn:.1f}%")
