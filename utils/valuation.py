"""
Monte Carlo intrinsic valuation -- master prompt v4.1, run MECHANICALLY.
=======================================================================

Every formula of v4.1 that is arithmetic runs here exactly as written
(Phase 2D engine, gates A-F, score->probability map, anchors, precedence
rule, rho / hurdle policy, verdict ladder). The parts v4.1 leaves to
analyst judgment are replaced by explicit, history-based defaults and
labelled MECHANICAL:

  scenario bands   from the company's own record (growth: recent CAGRs
                   +/- the spread of its annual growth; net margin: worst /
                   median / best of its history and TTM)
  1C scorecard     only the numeric rows (promoter, FII/DII, execution as
                   YoY profit growth, FCF quality, balance sheet); guidance,
                   CEO/CFO, governance, pledge are listed as NOT SCORED (0)
  modifiers        only promoter trend, FII/DII and earnings predictability
  peers            same sub-industry (a proxy for "same business model")
  event risk,      data/valuation_overrides.csv (ticker, key, value, note)
  policy cliff,    -- with any override present the label becomes
  SOTP, drivers    MECHANICAL + OVERRIDES

Override keys (data/valuation_overrides.csv: ticker, key, value, note), all optional:
  identity INDUSTRIAL|BFSI|COMMODITY|OUT   g_bear/g_base/g_bull (revenue growth, 0.12 = 12%)
  m_bear/m_base/m_bull (terminal net margin)   roe_bear/roe_base/roe_bull (lenders)
  mult_bear/mult_base/mult_bull   modifier_pct (eight-factor sum, %)   rerating_pass 1|0
  p_bear_pp / p_bull_pp (event adjustment, capped +/-20; must come with a changed bear path or
  Gate F1 fails)   event_note   weights FRONT|BALANCED|BACK   rho   hurdle   confidence LOW|MEDIUM|HIGH

Inputs (fundamentals_annual.py): data/fundamentals_annual.csv.gz,
data/fundamentals_quarterly.csv.gz (falls back to analysis/screener_raw.csv.gz),
data/monthly_prices.csv.gz, data/fundamentals_cache.csv (market cap, sector),
plus the live price. Screener figures are Rs crore.
"""
from __future__ import annotations

import json
import os
import weakref
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def ndtr(x):
    """Standard normal CDF (Abramowitz-Stegun 7.1.26 erf, |error| < 1.5e-7) -- avoids a SciPy dependency."""
    x = np.asarray(x, float)
    z = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * y)

ENGINE = "v6.2 Horizon Give-Back + Pivot Stage + ImpG Tilt + Business-Path MC (OOS-calibrated)"
N_DEFAULT = 10_000
SEED = 41
H = np.array([1, 2, 3])
WEIGHTS = {"FRONT": (0.5, 0.3, 0.2), "BALANCED": (0.34, 0.33, 0.33), "BACK": (0.2, 0.3, 0.5)}
PROB_MAP = [(4, (15, 55, 30)), (2, (20, 50, 30)), (0, (25, 50, 25)), (-2, (30, 50, 20)), (-99, (40, 45, 15))]
LADDER = [(20, "BUY"), (40, "ACCUMULATE"), (70, "HOLD"), (88, "REDUCE"), (101, "SELL/AVOID")]
BFSI_GRAN = {"Banks", "Finance"}
COMMODITY_GRAN = {"Ferrous Metals", "Non - Ferrous Metals", "Diversified Metals", "Minerals & Mining",
                  "Consumable Fuels", "Oil", "Metals & Minerals Trading", "Petroleum Products"}
EV_EBITDA_GRAN = {
    "Leisure Services", "Hospitality", "Telecom - Services", "Telecom - Equipment & Accessories",
    "Power", "Transport Infrastructure", "Transport Services", "Healthcare Services",
    "Gas", "Cement & Cement Products",
}
OUT_GRAN = {"Insurance": "insurance", "Realty": "NAV-driven real estate"}
# US (GICS sub-industries in data/sp500_tickers.csv)
BFSI_GRAN |= {"Regional Banks", "Diversified Banks", "Consumer Finance", "Investment Banking & Brokerage"}
COMMODITY_GRAN |= {"Oil & Gas Exploration & Production", "Integrated Oil & Gas", "Oil & Gas Refining & Marketing",
                   "Steel", "Copper", "Gold", "Aluminum", "Diversified Metals & Mining", "Commodity Chemicals",
                   "Fertilizers & Agricultural Chemicals", "Paper & Forest Products"}
OUT_GRAN.update({g: "insurance" for g in ("Property & Casualty Insurance", "Life & Health Insurance", "Multi-line Insurance",
                                          "Reinsurance", "Title Insurance")})
OUT_GRAN.update({"Multi-Sector Holdings": "conglomerate holding company (sum of parts)"})
US_FILES = dict(annual="data/us_fundamentals_annual.csv", quarterly="data/us_fundamentals_quarterly.csv",
                monthly="data/us_monthly_prices.csv", funda="data/us_fundamentals_cache.csv")
MIXED_GRAN = {"Diversified"}
KNOWN_LIMITS = ("Scenario inputs are judgments; the engine only guarantees the distribution faithfully represents "
                "them. Outcomes can land outside P5-P95. Multiple-dependent verdicts are timing-uncertain even when "
                "direction is right. The commodity/deep-cyclical track runs on an interim normalized-earnings "
                "approach after its original inverse-pairing mechanism failed live validation; its verdicts print "
                "INDICATIVE ONLY until the rebuilt track is validated. This is a probabilistic estimate for a "
                "decision framework, not investment advice.")
OVERRIDES = "data/valuation_overrides.csv"
REFERENCE = "data/valuation_v41_reference.csv"


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
@dataclass
class Context:
    annual: pd.DataFrame            # ticker, field, period, value
    quarterly: pd.DataFrame         # ticker, field, period, value
    monthly: pd.DataFrame           # date x ticker closes
    funda: pd.DataFrame             # fundamentals_cache, indexed by ticker
    overrides: dict = field(default_factory=dict)
    peer_cagr3: dict = field(default_factory=dict)
    features: pd.DataFrame = field(default_factory=pd.DataFrame)
    market: str = "IN"              # "US": SEC EDGAR files (us_fundamentals.py), money in USD 10 million units
    pulse: dict = field(default_factory=dict)       # V3-Cycle sub_industry -> state/tier/shield/b50/b200
    cap_cycle: dict = field(default_factory=dict)   # Edward Chancellor capital-cycle per sub_industry
    pit_as_of: object = None        # non-None when constructed via build_pit_context()
    peer_mult: pd.DataFrame = field(default_factory=pd.DataFrame)


def _read(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def load_context(root: str = ".", extended: bool = False, market: str = "IN") -> Context:
    """extended=True also loads the extended list's fundamentals (utils/extended.py). It is a separate
    context on purpose: adding those stocks to the default one would change the peer sets, and so the
    valuations, of the core universe. market="US" loads the S&P 500 files from SEC EDGAR instead."""
    from utils import fund_paths
    p = lambda f: fund_paths.resolve(f, root=root)
    if market == "US":
        return _load_us(p)
    A = _read(p("data/fundamentals_annual.csv"))
    Q = _read(p("data/fundamentals_quarterly.csv"))
    if extended:
        for f in ("data/fundamentals_ext_annual.csv", "data/fundamentals_annual_extra.csv"):
            x = _read(p(f))
            if not x.empty:
                A = pd.concat([A, x[~x.ticker.isin(set(A.ticker))].reindex(columns=A.columns)], ignore_index=True)
        x = _read(p("data/fundamentals_ext_quarterly.csv"))
        if not x.empty:
            Q = pd.concat([Q, x[~x.ticker.isin(set(Q.ticker))].reindex(columns=Q.columns)], ignore_index=True)
    if Q.empty:
        Q = _read(p("analysis/screener_raw.csv.gz")).rename(columns={"quarter": "period"})
    for df in (A, Q):
        if not df.empty:
            df["period"] = pd.to_datetime(df["period"])
    M = _read(p("data/monthly_prices.csv"))
    if not M.empty:
        M["date"] = pd.to_datetime(M["date"])
        M = M.pivot_table(index="date", columns="ticker", values="close").sort_index()
    F = _read(p("data/fundamentals_cache.csv"))
    F = F.set_index("ticker") if not F.empty else F
    ov = {}
    O = _read(os.path.join(root, OVERRIDES))
    for r in O.to_dict("records"):
        ov.setdefault(str(r["ticker"]).strip(), {})[str(r["key"]).strip()] = r["value"]
    ctx = Context(A, Q, M, F, ov)
    ctx.peer_cagr3 = _all_cagr3(A)
    ctx.peer_mult = _screener_multiples(A, Q)
    try:
        from utils import capital_cycle as _cc
        ctx.pulse = _cc.load_v3_cycle_map(root)
        ctx.cap_cycle = _cc.compute_sector_capital_cycle(A, F)
    except Exception:
        ctx.pulse = {}
        ctx.cap_cycle = {}
    ctx.features = None
    fp = features_fingerprint(root) if not extended else None
    if fp:                                  # the nightly run's copy, when it was built from these same files
        try:
            X = pd.read_parquet(os.path.join(root, FEATURES_FILE))
            if X.attrs.get("fingerprint") == fp or (len(X) and str(X.pop("_fp").iloc[0]) == fp):
                ctx.features = X.drop(columns="_fp", errors="ignore")
        except Exception:
            ctx.features = None
    if ctx.features is None:
        ctx.features = _features(A, F, M, Q)
    return ctx


def build_pit_context(
    base_ctx: Context,
    as_of: pd.Timestamp | str,
    prices_at_date: dict[str, float] | None = None,
    pulse_at_date: dict[str, dict] | None = None,
) -> Context:
    """
    Strictly causal Point-in-Time Context as of `as_of` (fixes all 4 PIT leaks for historical backtests):
      1. Slices `annual` (+60d lag) and `quarterly` (+45d / Q4 +60d fin, +21d SHP) strictly <= as_of.
      2. Recomputes PIT `peer_cagr3` and PIT `peer_mult` (using PIT prices & PIT shares = np/eps).
      3. Recomputes PIT `cap_cycle` strictly <= as_of (92d lag).
      4. Injects causal `pulse_at_date` (or empty dict so live 2026 pulse never leaks backward!).
    """
    pit = pd.Timestamp(as_of).tz_localize(None).normalize()
    A = base_ctx.annual
    if not A.empty:
        a_non_hl = A[~A["field"].isin(("mcap_cr", "price_scr"))].copy()
        a_pit = a_non_hl[a_non_hl["period"] + pd.Timedelta(days=60) <= pit]
    else:
        a_pit = A.copy()
    Q = base_ctx.quarterly
    if not Q.empty:
        sh_flds = {"promoters", "fii", "dii", "public", "govt", "holders"}
        is_sh = Q["field"].isin(sh_flds)
        lag_d = np.where(is_sh, 21, np.where(Q["period"].dt.month == 3, 60, 45))
        q_pit = Q[Q["period"] + pd.to_timedelta(lag_d, unit="D") <= pit].copy()
    else:
        q_pit = Q.copy()
    M = base_ctx.monthly
    m_pit = M[M.index <= pit].copy() if (M is not None and not M.empty) else pd.DataFrame()

    # Strip live valuation columns from F so they never leak into historical peers
    F_pit = base_ctx.funda.copy() if (base_ctx.funda is not None and not base_ctx.funda.empty) else pd.DataFrame()
    for _c in ("pe", "pb", "marketCap", "forwardPE", "pegRatio"):
        if _c in F_pit.columns:
            F_pit[_c] = np.nan

    # Recompute PIT multiples from PIT prices & PIT shares (np/eps from latest FY <= pit)
    pm = pd.DataFrame(columns=["pe", "pb", "ev_ebitda"], dtype=float)
    if prices_at_date and not a_pit.empty:
        # Derive PIT shares & book/borr/inv/ebitda
        a_last = a_pit.sort_values("period").groupby(["ticker", "field"])["value"].last().unstack()
        sh_map = {}
        if "np" in a_last.columns and "eps" in a_last.columns:
            valid_sh = (a_last["np"] > 0) & (a_last["eps"] > 0)
            sh_s = (a_last.loc[valid_sh, "np"] / a_last.loc[valid_sh, "eps"]).dropna()
            sh_map = sh_s.to_dict()
        # TTM np & op from q_pit (fallback to annual np/op when quarterly history doesn't go back that far)
        ttm_np_map, ttm_op_map = {}, {}
        if not q_pit.empty:
            for fld, dst in (("np", ttm_np_map), ("op", ttm_op_map)):
                qf = q_pit[(q_pit["field"] == fld) & q_pit["period"].dt.month.isin([3, 6, 9, 12])].sort_values("period")
                for t_, g_ in qf.groupby("ticker", sort=False):
                    g_ = g_.drop_duplicates(subset=["period"], keep="last")
                    if len(g_) >= 4 and (g_["period"].iloc[-1] - g_["period"].iloc[-4]).days <= 395:
                        dst[t_] = float(g_["value"].iloc[-4:].sum())
        rows_pm = {}
        for t_, px_ in prices_at_date.items():
            if not (np.isfinite(px_) and px_ > 0):
                continue
            sh = sh_map.get(t_)
            if not sh or not np.isfinite(sh) or sh <= 0:
                continue
            mc = px_ * sh  # Rs Cr
            np_v = ttm_np_map.get(t_, float(a_last.at[t_, "np"]) if (t_ in a_last.index and "np" in a_last.columns and pd.notna(a_last.at[t_, "np"])) else np.nan)
            op_v = ttm_op_map.get(t_, float(a_last.at[t_, "op"]) if (t_ in a_last.index and "op" in a_last.columns and pd.notna(a_last.at[t_, "op"])) else np.nan)
            eq = float(a_last.at[t_, "eq_cap"]) if (t_ in a_last.index and "eq_cap" in a_last.columns and pd.notna(a_last.at[t_, "eq_cap"])) else 0.0
            res = float(a_last.at[t_, "reserves"]) if (t_ in a_last.index and "reserves" in a_last.columns and pd.notna(a_last.at[t_, "reserves"])) else np.nan
            bk = eq + res if np.isfinite(res) else np.nan
            borr = float(a_last.at[t_, "borrowings"]) if (t_ in a_last.index and "borrowings" in a_last.columns and pd.notna(a_last.at[t_, "borrowings"])) else 0.0
            inv = float(a_last.at[t_, "investments"]) if (t_ in a_last.index and "investments" in a_last.columns and pd.notna(a_last.at[t_, "investments"])) else 0.0
            ev = max(mc + max(borr, 0.0) - 0.85 * max(inv, 0.0), 0.25 * mc)
            rows_pm[t_] = {
                "pe": (mc / np_v) if (np.isfinite(np_v) and np_v > 0) else np.nan,
                "pb": (mc / bk) if (np.isfinite(bk) and bk > 0) else np.nan,
                "ev_ebitda": (ev / op_v) if (np.isfinite(op_v) and op_v > 0) else np.nan,
            }
            if t_ in F_pit.index:
                F_pit.at[t_, "marketCap"] = mc * 1e7
                F_pit.at[t_, "pe"] = rows_pm[t_]["pe"]
                F_pit.at[t_, "pb"] = rows_pm[t_]["pb"]
        if rows_pm:
            pm = pd.DataFrame(rows_pm).T

    ctx = Context(a_pit, q_pit, m_pit, F_pit, {}, market=base_ctx.market, pit_as_of=pit)
    ctx.peer_cagr3 = _all_cagr3(a_pit)
    ctx.peer_mult = pm
    try:
        from utils import capital_cycle as _cc
        ctx.cap_cycle = _cc.compute_sector_capital_cycle(a_pit, F_pit, as_of=pit)
    except Exception:
        ctx.cap_cycle = {}
    ctx.pulse = dict(pulse_at_date) if pulse_at_date else {}
    ctx.features = pd.DataFrame()
    return ctx


def _load_us(p) -> Context:
    A, Q, F = _read(p(US_FILES["annual"])), _read(p(US_FILES["quarterly"])), _read(p(US_FILES["funda"]))
    for df in (A, Q):
        if not df.empty:
            df["period"] = pd.to_datetime(df["period"])
    M = _read(p(US_FILES["monthly"]))
    if not M.empty:
        M["date"] = pd.to_datetime(M["date"])
        M = M.pivot_table(index="date", columns="ticker", values="close").sort_index()
    F = F.set_index("ticker") if not F.empty else F
    ov = {}
    for r in _read(p("data/us_valuation_overrides.csv")).to_dict("records"):
        ov.setdefault(str(r["ticker"]).strip(), {})[str(r["key"]).strip()] = r["value"]
    ctx = Context(A, Q, M, F, ov, market="US")
    ctx.peer_cagr3 = _all_cagr3(A)
    ctx.peer_mult = _screener_multiples(A, Q)
    ctx.features = _features(A, F, M, Q)
    return ctx


FEATURES_FILE = "data/cache/valuation_features.parquet"
FEATURES_VERSION = "f3"


def features_fingerprint(root: str = ".") -> str:
    """Content hashes of the files the peer features are built from (CRLF-normalized so Windows & Linux match)."""
    import hashlib
    from utils import fund_paths
    parts = [FEATURES_VERSION]               # a change to _features must not reuse features built by the old code
    for f in ("data/fundamentals_annual.csv", "data/fundamentals_quarterly.csv", "data/monthly_prices.csv",
              "data/fundamentals_cache.csv"):
        q = fund_paths.resolve(f, root=root)
        if os.path.exists(q):
            h = hashlib.sha256()
            is_gz = q.endswith(".gz")
            carry = b""
            with open(q, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    if is_gz:
                        h.update(chunk)
                    else:
                        data = (carry + chunk).replace(b"\r\n", b"\n")
                        if data.endswith(b"\r"):
                            carry, data = b"\r", data[:-1]
                        else:
                            carry = b""
                        h.update(data)
            if carry:
                h.update(carry)
            parts.append(h.hexdigest()[:16])
        else:
            parts.append("0")
    return "|".join(parts)


def save_features(ctx: "Context", root: str = ".") -> None:
    """Written by the nightly valuation run: building the features took ~10-25 s on each dashboard restart."""
    X = ctx.features.copy()
    X["_fp"] = features_fingerprint(root)
    X.to_parquet(os.path.join(root, FEATURES_FILE))


PEER_FIT_WEAK = 0.22          # mean rank distance of the chosen peers above which they are a poor match
FAMILY = {"Chemicals": "chem-pharma", "Pharma & Healthcare": "chem-pharma", "Capital Goods": "industrial",
          "Aerospace & Defense": "industrial", "Infrastructure": "industrial", "Power & Utilities": "utilities",
          "Oil & Gas": "energy", "Metals & Mining": "materials", "Cement & Materials": "materials",
          "Consumer Goods": "consumer-staples", "Consumer Durables": "consumer-discretionary",
          "Retail": "consumer-discretionary", "Textiles": "consumer-discretionary", "Hospitality": "hospitality",
          "Media": "media", "Telecom": "telecom", "IT & Technology": "tech", "Auto": "auto",
          "Banking": "fin", "Financial Services": "fin", "Real Estate": "realty", "Insurance": "insurance",
          "Diversified": "diversified",
          # US (GICS sectors)
          "Information Technology": "tech", "Health Care": "chem-pharma", "Financials": "fin", "Industrials": "industrial",
          "Consumer Discretionary": "consumer-discretionary", "Consumer Staples": "consumer-staples", "Energy": "energy",
          "Materials": "materials", "Utilities": "utilities", "Real Estate": "realty", "Communication Services": "services"}


def _features(A, F, M=None, Q=None) -> pd.DataFrame:
    """Business-model fingerprint per stock: 5Y median operating margin, 5Y median ROCE, capital
    intensity (fixed assets / sales), 3Y sales CAGR, 5Y median ROE (lenders), the multiple the market has
    paid over 5 years (separates branded from commodity businesses that look alike on margins), promoter
    holding (separates PSU from private lenders), and margin volatility (commodity test)."""
    if A.empty or F is None or len(F) == 0:
        return pd.DataFrame()
    rows = {}
    # promoter holding per ticker, looked up once (filtering the whole quarterly frame per stock was most of the
    # ~25 s this took on each restart). Same value as before: the latest period's figure.
    prom_last = {}
    if Q is not None and len(Q) and "ticker" in Q:
        pq_all = Q[Q.field == "promoters"]
        for t_, pq in pq_all.groupby("ticker", sort=False):
            prom_last[t_] = float(pq.sort_values("period").value.iloc[-1])
    _med = lambda s: float(s.dropna().median()) if len(s.dropna()) else np.nan
    for t, g in A.groupby("ticker"):
        # Screener's headline market cap and price are stored dated the scrape day. Fiscal-year rows come from statements only.
        g_sorted = g.sort_values("period")
        piv = g_sorted[~g_sorted.field.isin(("mcap_cr", "price_scr"))].pivot_table(
            index="period", columns="field", values="value", aggfunc="last").sort_index()
        if "np" not in piv:
            continue
        piv = _fy(piv).iloc[-6:]
        eq_col = piv["eq_cap"].fillna(0.0) if "eq_cap" in piv else pd.Series(0.0, index=piv.index)
        res_col = piv["reserves"] if "reserves" in piv else pd.Series(np.nan, index=piv.index)
        book = eq_col + res_col
        sales = piv["sales"] if "sales" in piv else pd.Series(np.nan, index=piv.index)
        attr = np.nan
        mc_ = g_sorted[g_sorted.field == "mcap_cr"].value
        px_ = g_sorted[g_sorted.field == "price_scr"].value
        has_mc_px = len(mc_) and len(px_) and np.isfinite(px_.iloc[-1]) and px_.iloc[-1] > 0 and np.isfinite(mc_.iloc[-1])
        if "eps" in piv and t in getattr(F, "index", []) and pd.notna(piv["np"].iloc[-1]) and piv["np"].iloc[-1] > 0 and has_mc_px:
            attr = float(piv["eps"].iloc[-1] * mc_.iloc[-1] / px_.iloc[-1] / piv["np"].iloc[-1])
        own_m = np.nan
        if M is not None and len(M) and t in M.columns and has_mc_px and mc_.iloc[-1] > 0:
            sh = mc_.iloc[-1] / px_.iloc[-1]
            pxm = M[t].dropna()
            pxm = pxm[pxm.index >= pxm.index.max() - pd.DateOffset(years=5)]
            t_ = (BFSI_GRAN & {str(F.at[t, "sector_granular"]) if t in F.index else ""})
            src = (book if t_ else piv["np"] * (attr if np.isfinite(attr) and 0.6 <= attr < 0.95 else 1.0)).dropna()
            if len(src) and len(pxm):
                lev = pd.Series(src.values, index=src.index + pd.Timedelta(days=60)).sort_index().reindex(pxm.index, method="ffill") / sh
                mm = (pxm / lev)[lev > 0]
                mm = mm[mm < (15 if t_ else 150)]
                own_m = float(mm.median()) if len(mm) >= 12 else np.nan
        prom = prom_last.get(t, np.nan)
        opm_s = piv["opm"].dropna() if "opm" in piv else pd.Series(dtype=float)
        npy = piv["np"].dropna()
        np_g_hist = npy.pct_change(fill_method=None).where(npy.shift(1) > 0).dropna()
        roe_s = (piv["np"] / book.where(book > 0)).replace([np.inf, -np.inf], np.nan)
        fa_val = float(piv["fixed_assets"].iloc[-1] / sales.iloc[-1]) if ("fixed_assets" in piv and pd.notna(piv["fixed_assets"].iloc[-1]) and pd.notna(sales.iloc[-1]) and sales.iloc[-1] > 0) else np.nan
        rows[t] = dict(attr=attr, own_mult=own_m, promoters=prom,
                       opm_range=float(opm_s.max() - opm_s.min()) if len(opm_s) >= 3 else np.nan,
                       np_drop=float(np_g_hist.min()) if len(npy) >= 3 and len(np_g_hist) else np.nan,
                       opm=_med(piv["opm"]) if "opm" in piv else np.nan,
                       roce=_med(piv["roce"]) if "roce" in piv else np.nan,
                       fa_int=fa_val,
                       g3=_cagr(sales, 3), roe=_med(roe_s))
    X = pd.DataFrame(rows).T
    X = X.join(F[["sector", "sector_granular", "pe", "pb", "marketCap"]], how="left")
    X["family"] = X["sector"].map(FAMILY).fillna("other")
    # service businesses inside a manufacturing sector get their own family (hospitals are not API makers)
    X.loc[X.sector_granular.isin(["Healthcare Services", "Healthcare Equipment & Supplies"]), "family"] = "healthcare-services"
    return X


SUB_TIGHT, SUB_MIN, SUB_BAND = 0.65, 6, 1.5    # hybrid rule (pre-registered, analysis/VALUATION_AUDIT.md)


def _sub_pool(ctx: "Context", t: str, ident: str):
    """
    The sub-industry is the peer pool when it is a coherent business model AND the stock is priced like a
    member: P/E (P/B for lenders) spread IQR/median <= 0.65, >= 6 members, and the stock's own 5Y multiple
    within [P25 / 1.5, P75 x 1.5] of the members' multiples. Otherwise None (match across the family).
    """
    X, F = ctx.features, ctx.funda
    if X.empty or t not in X.index:
        return None
    g = X.at[t, "sector_granular"]
    col, cap_ = ("pb", 60) if ident == "BFSI" else ("pe", 400)
    mem = F.index[(F.sector_granular == g) & (F.index != t)]
    mem = [x for x in mem if not (x in X.index and 0.3 < X.at[x, "attr"] < 0.6)]       # no holdcos
    v = pd.to_numeric(F.loc[mem, col], errors="coerce")
    v = v[(v > 0) & (v < cap_)]
    if len(v) < SUB_MIN:
        return None
    q25, q50, q75 = v.quantile([.25, .5, .75])
    own = X.at[t, "own_mult"]
    if (q75 - q25) / q50 > SUB_TIGHT or not np.isfinite(own) or not (q25 / SUB_BAND <= own <= q75 * SUB_BAND):
        return None
    return list(v.index)


def business_peers(ctx: "Context", t: str, ident: str, k: int = 8, with_fit: bool = False, hybrid: bool = True):
    """
    Same-business-model peers (v4.1 Phase 2C): nearest neighbours on the business fingerprint within the
    sector family (chemicals and pharma share one, so a pharma-intermediates maker can match CDMO/API names).
    Distance on within-family percentile ranks; same sub-industry gets a mild preference.
    """
    X = ctx.features
    empty = ([], np.nan) if with_fit else []
    if X.empty or t not in X.index:
        return empty
    me = X.loc[t]
    col = "pb" if ident == "BFSI" else "pe"
    ok = (X.index != t) & (pd.to_numeric(X[col], errors="coerce") > 0) & ~X.attr.between(0.3, 0.6)  # no holdcos
    sub = _sub_pool(ctx, t, ident) if hybrid else None
    if sub is not None:
        # coherent sub-industry and the stock is priced like a member: nearest members of it
        pool = X[X.index.isin(sub) & ok]
        feats = ({"roe": 1.0, "g3": 0.7, "own_mult": 1.0, "promoters": 1.0} if ident == "BFSI" else
                 {"opm": 1.0, "roce": 1.0, "fa_int": 0.8, "g3": 0.5, "own_mult": 1.0})
    elif ident == "COMMODITY":
        # commodity producers value against other producers, whatever their sector label
        pool = X[ok & X.sector_granular.isin(COMMODITY_GRAN)]
        feats = {"opm": 1.0, "roce": 1.0, "fa_int": 0.8, "own_mult": 1.0}
    elif ident == "BFSI":
        pool = X[ok & (X.family == me.family)]
        # banks with banks, NBFCs with NBFCs (deposit franchise vs wholesale funding); promoter holding
        # separates PSU from private franchises
        same = pool[pool.sector_granular == me.sector_granular]
        pool = same if len(same) >= 5 else pool[pool.sector_granular.isin(BFSI_GRAN)]
        feats = {"roe": 1.0, "g3": 0.7, "own_mult": 1.0, "promoters": 1.0}
    else:
        pool = X[ok & (X.family == me.family) & ~X.sector_granular.isin(BFSI_GRAN)]
        feats = {"opm": 1.0, "roce": 1.0, "fa_int": 0.8, "g3": 0.5, "own_mult": 1.0}
    if len(pool) < 3:
        return empty
    allx = pd.concat([pool, X.loc[[t]]])
    d = pd.Series(0.0, index=pool.index)
    wsum = 0.0
    for f_, w_ in feats.items():
        r = pd.to_numeric(allx[f_], errors="coerce").rank(pct=True)
        if pd.isna(r.get(t)):
            continue
        d += w_ * (r.loc[pool.index].fillna(0.5) - r.loc[t]) ** 2
        wsum += w_
    if not wsum:
        return empty
    d = np.sqrt(d / wsum) * np.where(pool.sector_granular == me.sector_granular, 0.85, 1.0)
    d = d.sort_values()
    peers = list(d.index[:k])
    return (peers, float(d.iloc[:k].mean())) if with_fit else peers


_GROUPS: dict = {}


def _screener_multiples(A, Q) -> pd.DataFrame:
    """
    P/E, P/B, and EV/EBITDA per stock from the same Screener figures the rest of the valuation uses:
    market cap / last-four-quarter net profit, market cap / book, and EV / last-four-quarter EBITDA.
    """
    if A is None or A.empty:
        return pd.DataFrame(columns=["pe", "pb", "ev_ebitda"])
    a = A[A.field.isin(["mcap_cr", "eq_cap", "reserves", "borrowings", "investments", "op"])].sort_values("period")
    last = a.groupby(["ticker", "field"])["value"].last().unstack()
    out = pd.DataFrame(index=last.index, columns=["pe", "pb", "ev_ebitda"], dtype=float)
    if Q is not None and not Q.empty:
        for fld, target in (("np", "ttm_np"), ("op", "ttm_op")):
            q = Q[(Q.field == fld) & Q.period.dt.month.isin([3, 6, 9, 12])].sort_values("period")
            if q.empty:
                continue
            fresh = q.period.max() - pd.Timedelta(days=270)
            ttm_map = {}
            for t_, g_ in q.groupby("ticker", sort=False):
                g_ = g_.drop_duplicates(subset=["period"], keep="last")
                if len(g_) < 4 or g_["period"].iloc[-1] < fresh:
                    continue
                q4 = g_["period"].iloc[-4:].to_numpy()
                if (pd.Timestamp(q4[-1]) - pd.Timestamp(q4[0])).days <= 395 and all(
                    (pd.Timestamp(q4[j]) - pd.Timestamp(q4[j - 1])).days <= 140 for j in range(1, 4)
                ):
                    ttm_map[t_] = float(g_["value"].iloc[-4:].sum())
            ttm = pd.Series(ttm_map, dtype=float).reindex(last.index)
            if target == "ttm_np":
                out["pe"] = (last.get("mcap_cr") / ttm).where(lambda x: x > 0)
            else:
                mc = last.get("mcap_cr")
                borr = last.get("borrowings", pd.Series(0.0, index=last.index)).fillna(0.0).clip(lower=0.0)
                inv = last.get("investments", pd.Series(0.0, index=last.index)).fillna(0.0).clip(lower=0.0)
                ebitda = ttm.fillna(last["op"]) if "op" in last.columns else ttm
                if mc is not None:
                    ev = (mc + borr - 0.85 * inv).clip(lower=0.25 * mc)
                    out["ev_ebitda"] = (ev / ebitda).where((ebitda > 0) & (ev > 0))
    if {"eq_cap", "reserves", "mcap_cr"} <= set(last.columns):
        book = last["eq_cap"].fillna(0) + last["reserves"]
        out["pb"] = (last["mcap_cr"] / book).where(book > 0)
    return out


def _peer_col(ctx, idx, col):
    """Screener multiple for each ticker in `idx`, Yahoo's cached one where Screener has none."""
    yh = pd.to_numeric(ctx.funda[col].reindex(idx), errors="coerce") if col in ctx.funda.columns else pd.Series(np.nan, index=idx)
    pm = getattr(ctx, "peer_mult", None)
    if pm is None or pm.empty:
        return yh
    return pm[col].reindex(idx).astype(float).fillna(yh)


def yoy_change_aligned(s: pd.Series, tol_days: int = 45) -> float:
    """Latest value minus the value one year earlier, matched by date (365 +/- tol_days).

    Positional lookups (``iloc[-5]``) silently compare against a 15-21 month old quarter when a
    quarter is missing from the feed (guardrail 5). Returns NaN when no quarter falls in the window.
    """
    if s is None or len(s) < 2:
        return np.nan
    s = s.dropna().sort_index()
    if len(s) < 2:
        return np.nan
    last_dt = pd.Timestamp(s.index[-1])
    gaps = np.abs((last_dt - pd.DatetimeIndex(s.index[:-1])).days - 365)
    k = int(np.argmin(gaps))
    if gaps[k] > tol_days:
        return np.nan
    return float(s.iloc[-1] - s.iloc[k])


def _series(df, ticker, fld):
    """
    One (ticker, field) series, from a per-frame index built once (the frames are large).

    The index is keyed by id(df), and ids are reused once a frame is freed. When the dashboard's
    cached context expired or the data files changed, a new frame could land on an old frame's id
    and be served that frame's series -- e.g. annual March-2025 profit read as the "latest quarter",
    so valuation reported "stale" until a fresh fetch. A weak reference now proves the cached index
    belongs to this very frame.
    """
    key = id(df)
    hit = _GROUPS.get(key)
    if hit is None or hit[0]() is not df:
        if len(_GROUPS) > 8:
            _GROUPS.clear()
        hit = _GROUPS[key] = (weakref.ref(df), _GroupIndex(df))
    return hit[1].get(ticker, fld)


class _GroupIndex:
    """
    (ticker, field) -> rows, from one stable sort of the frame. Building a Series for each of ~44,000
    groups up front took about 20 s per frame, the first time a stock was valued after each restart;
    a series is now cut from the sorted arrays when asked for.
    """
    def __init__(self, df):
        self.pos, self.period, self.value = {}, None, None
        if df is None or df.empty:
            return
        d = df[["ticker", "field", "period", "value"]]
        order = np.lexsort((pd.to_datetime(d["period"]).values, d["field"].astype(str).values, d["ticker"].astype(str).values))
        d = d.iloc[order]                                   # lexsort is stable: equal periods keep file order
        self.period = pd.DatetimeIndex(pd.to_datetime(d["period"]).values)
        self.value = d["value"].values
        t, f = d["ticker"].astype(str).values, d["field"].astype(str).values
        cut = np.flatnonzero((t[1:] != t[:-1]) | (f[1:] != f[:-1])) + 1
        starts, ends = np.r_[0, cut], np.r_[cut, len(d)]
        self.pos = {(t[i], f[i]): (i, j) for i, j in zip(starts, ends)}

    def get(self, ticker, fld):
        ij = self.pos.get((ticker, fld))
        if ij is None:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        i, j = ij
        s = pd.Series(self.value[i:j], index=self.period[i:j])
        return s[~s.index.duplicated(keep="last")]


def _fy(s):
    """Annual series restricted to one row per fiscal year, preserving pre-switch history for FY-end switchers."""
    if s.empty:
        return s
    s = s.sort_index()
    kept_pos = []
    last_kept = None
    for pos in range(len(s) - 1, -1, -1):
        dt = pd.Timestamp(s.index[pos])
        if last_kept is None or (last_kept - dt).days >= 220:
            kept_pos.append(pos)
            last_kept = dt
    return s.iloc[sorted(kept_pos)]


def _all_cagr3(A):
    out = {}
    if A.empty:
        return out
    S = A[A.field == "sales"]
    for t, g in S.groupby("ticker"):
        s = _fy(g.set_index("period")["value"].sort_index())
        if len(s) >= 4 and s.iloc[-4] > 0 and s.iloc[-1] > 0:
            out[t] = (s.iloc[-1] / s.iloc[-4]) ** (1 / 3) - 1
    return out


# ----------------------------------------------------------------------------
# triangular bands and the Phase 2D engine
# ----------------------------------------------------------------------------
def tri_inv(u, a, c, b):
    """Inverse CDF of Tri(a, c, b), vectorized over u (a <= c <= b)."""
    a, c, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(c, float), np.asarray(b, float))
    w = np.maximum(b - a, 1e-12)
    fc = (c - a) / w
    lo = a + np.sqrt(np.clip(u * w * (c - a), 0, None))
    hi = b - np.sqrt(np.clip((1 - u) * w * (b - c), 0, None))
    return np.where(u < fc, lo, hi)


def _pad(a, c, b):
    """Minimum band width 2% of the mode (zero-width bands crash the inverse)."""
    need = 0.02 * abs(c)
    if b - a < need:
        extra = (need - (b - a)) / 2
        a, b = a - extra, b + extra
    return a, c, b


def bands(bear, base, bull, floor=None):
    """(a, c, b) per regime for one lever value set. BEAR lower edge floored at 0.25*bear, never < 0."""
    lo = bear - 0.5 * (base - bear)
    lo = max(lo, 0.25 * bear, 0.0) if bear > 0 else max(lo, 0.0)
    if floor is not None:
        lo = max(lo, min(floor, bear))
    return [_pad(lo, bear, base), _pad(bear, base, bull), _pad(base, bull, bull + 0.5 * (bull - base))]


def tri_mean(t):
    return (t[0] + t[1] + t[2]) / 3


def simulate(lever, mult, probs, rho, w, r, n=N_DEFAULT, seed=SEED, mult_floor=None, link=True, rho_regime=None):
    """
    lever: {"bear": [y1,y2,y3], "base": [...], "bull": [...]}; mult: {"bear": m, ...}
    probs: (p_bear, p_base, p_bull) summing to 1. Returns V and per-trial regime.
    link=False draws the multiple independently of the lever (Gate C implementation check).
    """
    rng = np.random.default_rng(seed)
    rr = 0.0 if rho_regime is None else rho_regime
    ze = rng.standard_normal(n)
    zr = rr * ze + np.sqrt(1 - rr ** 2) * rng.standard_normal(n)
    e2 = rng.standard_normal(n)
    zp = (rho * ze + np.sqrt(1 - rho ** 2) * e2) if link else e2
    ur, ue, up = ndtr(zr), ndtr(ze), ndtr(zp)
    reg = np.where(ur < probs[0], 0, np.where(ur < probs[0] + probs[1], 1, 2))
    mb = bands(mult["bear"], mult["base"], mult["bull"], floor=mult_floor)
    m = np.empty(n)
    for k in range(3):
        sel = reg == k
        m[sel] = tri_inv(up[sel], *mb[k])
    V = np.zeros(n)
    for j, h in enumerate(H):
        lb = bands(lever["bear"][j], lever["base"][j], lever["bull"][j])
        lev = np.empty(n)
        for k in range(3):
            sel = reg == k
            lev[sel] = tri_inv(ue[sel], *lb[k])
        V += w[j] * lev * m / (1 + r) ** h
    return V, reg


def blends(lever, mult, w, r):
    """Deterministic scenario blends at the modes."""
    return {s: float(sum(w[j] * lever[s][j] * mult[s] / (1 + r) ** h for j, h in enumerate(H)))
            for s in ("bear", "base", "bull")}


def analytic_mean(lever, mult, probs, w, r, mult_floor=None):
    mb = bands(mult["bear"], mult["base"], mult["bull"], floor=mult_floor)
    tot = 0.0
    for k, s in enumerate(("bear", "base", "bull")):
        em = tri_mean(mb[k])
        for j, h in enumerate(H):
            lb = bands(lever["bear"][j], lever["base"][j], lever["bull"][j])
            tot += probs[k] * w[j] * tri_mean(lb[k]) * em / (1 + r) ** h
    return tot


def simulate_lognormal(fv_bear: float, fv_base: float, fv_bull: float, probs: tuple,
                       u_mult: float = 1.0, n: int = N_DEFAULT, seed: int = SEED):
    """
    Calibrated log-normal fundamental fair-value simulation (v5.0):
      - Strictly positive, zero artificial right-skew from floored triangles.
      - Regime mixture over (bear, base, bull) with fundamental dispersion scaled by u_mult
        (OPM stability, cash conversion, history depth, leverage — never trailing price noise).
      - Returns (V, reg, analytic_mean_val).
    """
    b0 = max(float(fv_bear), 1e-6)
    b1 = max(float(fv_base), b0 * 1.02)
    b2 = max(float(fv_bull), b1 * 1.02)
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    reg = np.where(u < probs[0], 0, np.where(u < probs[0] + probs[1], 1, 2))
    # Log-standard deviations calibrated so Bear..Base..Bull naturally spans ~P15..P50..P85
    s_lo = float(np.clip(np.log(b1 / b0) * 0.38 * u_mult, 0.06, 0.28))
    s_md = float(np.clip(0.5 * (np.log(b1 / b0) + np.log(b2 / b1)) * 0.35 * u_mult, 0.06, 0.24))
    s_hi = float(np.clip(np.log(b2 / b1) * 0.38 * u_mult, 0.06, 0.28))
    mus = (np.log(b0), np.log(b1), np.log(b2))
    sigs = (s_lo, s_md, s_hi)
    z = rng.standard_normal(n)
    V = np.empty(n, dtype=float)
    am = 0.0
    for k in range(3):
        sel = reg == k
        # Median-preserving log-normal centered at scenario mode b_k
        V[sel] = np.exp(mus[k] + sigs[k] * z[sel])
        am += probs[k] * float(np.exp(mus[k] + 0.5 * sigs[k] ** 2))
    return V, reg, float(am)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _cagr(s, years):
    s = s.dropna()
    if len(s) <= years or s.iloc[-1 - years] <= 0 or s.iloc[-1] <= 0:
        return np.nan
    return (s.iloc[-1] / s.iloc[-1 - years]) ** (1 / years) - 1


def _verdict(pct, conf, gates_ok, severe_ok=True):
    if pct is None or not np.isfinite(pct):
        return "NOT VALUED"
    v = LADDER[-1][1]
    for cut, lab in LADDER:
        if pct < cut:
            v = lab
            break
    if gates_ok and severe_ok and conf in ("MEDIUM", "HIGH"):
        if pct < 5:
            v = "STRONG BUY"
        elif pct > 95:
            v = "STRONG SELL/AVOID"
    return v


def _order(lever: dict) -> dict:
    """bear <= 0.98 base <= bull / 1.02 at every horizon, bear >= 5% of base (bands must never invert)."""
    for j in range(3):
        b = lever["base"][j]
        lever["bear"][j] = float(min(max(lever["bear"][j], 0.05 * b), 0.98 * b))
        lever["bull"][j] = float(max(lever["bull"][j], 1.02 * b))
    return lever


def _ov(ov, key, default=np.nan, cast=float):
    if key not in ov:
        return default
    try:
        return cast(ov[key])
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------
def value_stock(ticker: str, ctx: Context, price: float | None = None, n: int = N_DEFAULT,
                knobs: bool = True, hi52: float | None = None, lo52: float | None = None,
                as_of: pd.Timestamp | str | None = None) -> dict:
    """Full mechanical v4.1 run for one stock. Returns a dict (see keys at the end)."""
    us = getattr(ctx, "market", "IN") == "US"
    t = ticker.upper().replace(".", "-") if us else ticker if ticker.endswith(".NS") else ticker + ".NS"
    ov = ctx.overrides.get(t.replace(".NS", ""), ctx.overrides.get(t, {}))
    out = {"ticker": t.replace(".NS", ""), "engine": ENGINE, "notes": [], "label": "MECHANICAL"}
    note = out["notes"].append
    if ov:
        out["label"] = "MECHANICAL + OVERRIDES"

    f = ctx.funda.loc[t] if t in ctx.funda.index else None
    gran = f["sector_granular"] if f is not None else ""
    gran = gran if isinstance(gran, str) else ""       # NaN for a stock with no sub-industry
    raw_name = f["name"] if f is not None and "name" in f else t
    name = str(raw_name) if pd.notna(raw_name) and str(raw_name).strip() else t
    out.update(name=name, sector=f["sector"] if f is not None else "", sub_industry=gran)
    if price is None or not np.isfinite(price):
        return {**out, "status": "NO PRICE"}
    mcap = float(f["marketCap"]) if f is not None and pd.notna(f.get("marketCap")) else np.nan

    # ---- scope -----------------------------------------------------------
    ident = str(ov.get("identity", "")).upper() or None
    if ident == "OUT" or gran in OUT_GRAN or "REIT" in gran or any(k in name.upper() for k in (" REIT", "INVIT", " TRUST")):
        why = OUT_GRAN.get(gran, "REIT/InvIT/trust")
        return {**out, "status": "OUT OF SCOPE", "reason": f"{why} -- outside the framework's identities"}
    pit_cutoff = pd.Timestamp(as_of).tz_localize(None).normalize() if as_of is not None else None

    def _q_pit(fld: str, *, shareholding: bool = False) -> pd.Series:
        s = _series(ctx.quarterly, t, fld)
        if pit_cutoff is None or s.empty:
            return s
        if shareholding:
            return s[s.index + pd.Timedelta(days=21) <= pit_cutoff]
        lag = pd.to_timedelta(np.where(s.index.month == 3, 60, 45), unit="D")
        return s[s.index + lag <= pit_cutoff]

    q_np, q_sales = _q_pit("np"), _q_pit("sales")
    q_np = q_np[q_np.index.month.isin([3, 6, 9, 12])]
    q_sales = q_sales[q_sales.index.month.isin([3, 6, 9, 12])]
    if len(q_np) < 4:
        return {**out, "status": "OUT OF SCOPE", "reason": "fewer than 4 reported quarters"}
    ref_day = pit_cutoff if pit_cutoff is not None else pd.Timestamp.today()
    if q_np.index.max() < ref_day - pd.Timedelta(days=270):
        return {**out, "status": "NO DATA", "reason": f"latest reported quarter is {q_np.index.max():%b %Y} -- stale"}
    q_np_idx = q_np.index[-4:]
    if (q_np_idx[-1] - q_np_idx[0]).days > 395 or any((q_np_idx[i] - q_np_idx[i - 1]).days > 140 for i in range(1, 4)):
        return {**out, "status": "OUT OF SCOPE", "reason": "last 4 reported quarters have a gap"}
    ttm_np = float(q_np.iloc[-4:].sum())
    ttm_sales = np.nan
    if len(q_sales) >= 4:
        q_s_idx = q_sales.index[-4:]
        if (q_s_idx[-1] - q_s_idx[0]).days <= 395 and all((q_s_idx[i] - q_s_idx[i - 1]).days <= 140 for i in range(1, 4)):
            ttm_sales = float(q_sales.iloc[-4:].sum())
    if ttm_np <= 0:
        return {**out, "status": "OUT OF SCOPE", "reason": "TTM net profit is not positive -- EPS x PE undefined"}
    sc_mcap, sc_px = _series(ctx.annual, t, "mcap_cr"), _series(ctx.annual, t, "price_scr")
    def A(fld: str) -> pd.Series:
        s = _fy(_series(ctx.annual, t, fld))
        if pit_cutoff is None or s.empty:
            return s
        return s[s.index + pd.Timedelta(days=60) <= pit_cutoff]

    def A_fy_pnl(fld: str, pnl_dates: pd.DatetimeIndex) -> pd.Series:
        """Annual BS series aligned to P&L fiscal-year dates so Screener H1 Sep-30 rows never drop FY Mar-31."""
        raw = _series(ctx.annual, t, fld)
        if pit_cutoff is not None and not raw.empty:
            raw = raw[raw.index + pd.Timedelta(days=60) <= pit_cutoff]
        if raw.empty:
            return raw
        if len(pnl_dates):
            aligned = raw.reindex(raw.index.intersection(pnl_dates)).dropna()
            if not aligned.empty:
                return _fy(aligned)
        return _fy(raw)

    # PIT-safe share count: when as_of is passed, prefer trailing PIT np/eps over today's Screener snapshot
    _pit_sh = np.nan
    if pit_cutoff is not None:
        _a_np_sh, _a_eps_sh = A("np"), A("eps")
        _sh_idx = _a_np_sh.index.intersection(_a_eps_sh.index)
        if len(_sh_idx) and _a_np_sh.loc[_sh_idx[-1]] > 0 and _a_eps_sh.loc[_sh_idx[-1]] > 0:
            _pit_sh = float(_a_np_sh.loc[_sh_idx[-1]] / _a_eps_sh.loc[_sh_idx[-1]])
    if np.isfinite(_pit_sh) and _pit_sh > 0:
        shares = _pit_sh
        mcap = shares * price * 1e7
    elif len(sc_mcap) and len(sc_px) and sc_px.iloc[-1] > 0:
        shares = float(sc_mcap.iloc[-1] / sc_px.iloc[-1])        # crore shares, Screener, same moment
        mcap = shares * price * 1e7
    elif not np.isfinite(mcap) or mcap <= 0:
        return {**out, "status": "NO DATA", "reason": "market cap missing"}
    else:
        shares = mcap / 1e7 / price                              # fallback: cache market cap / live price
        note("share count from the cached market cap and today's price (Screener headline missing) -- "
             "off by the price move since the cache date")
    # Attributable share of consolidated profit: Screener's consolidated "Net Profit" includes minority
    # interests; reported EPS does not. attr = latest FY EPS x shares / FY net profit (a split or bonus
    # since the FY pushes it above 1 -> ignored). < 60% = holding company -> out of scope (SOTP problem).
    attr = 1.0
    if "basis" in ctx.annual.columns:
        _b_sub = ctx.annual.loc[ctx.annual.ticker == t, "basis"].dropna()
        basis = str(_b_sub.iloc[0]) if len(_b_sub) else ""
    else:
        basis = ""
    _np, _eps = A("np"), A("eps")
    if basis == "consolidated" and len(_np) and len(_eps) and _np.iloc[-1] > 0:
        ratio = float(_eps.iloc[-1] * shares / _np.iloc[-1])
        if 0.3 < ratio < 0.6 and "identity" not in ov:
            return {**out, "status": "OUT OF SCOPE", "reason": f"holding company / large minority interests: owners "
                    f"get ~{ratio:.0%} of consolidated profit -- a sum-of-parts problem, not a multiple problem"}
        if 0.6 <= ratio < 0.95:
            attr = ratio
            note(f"minority interests: owners get {ratio:.0%} of consolidated profit -- EPS and the own-multiple "
                 "history use the attributable share")
    out["attributable"] = attr
    ttm_eps = ttm_np * attr / shares
    a_sales, a_np = A("sales"), A("np")
    a_book = (A("eq_cap") + A("reserves")).dropna()
    a_cfo, a_cfi, a_roce, a_pay = A("cfo"), A("cfi"), A("roce"), A("payout")
    a_borr = A("borrowings")
    a_op, a_opm, a_dep, a_int, a_pbt = A("op"), A("opm"), A("dep"), A("interest"), A("pbt")
    a_fa, a_cwip, a_inv = A("fixed_assets"), A("cwip"), A("investments")
    # FY-aligned BS series (excludes Screener H1 Sep-30 BS-only rows that otherwise make _fy() drop Mar-31 FY!)
    _pnl_fy_idx = a_op.index.union(a_sales.index).union(a_np.index)
    a_book_fy = (A_fy_pnl("eq_cap", _pnl_fy_idx) + A_fy_pnl("reserves", _pnl_fy_idx)).dropna()
    a_borr_fy = A_fy_pnl("borrowings", _pnl_fy_idx)
    a_inv_fy = A_fy_pnl("investments", _pnl_fy_idx)
    a_fa_fy = A_fy_pnl("fixed_assets", _pnl_fy_idx)
    a_cwip_fy = A_fy_pnl("cwip", _pnl_fy_idx)
    q_op = _q_pit("op")
    q_op = q_op[q_op.index.month.isin([3, 6, 9, 12])]
    q_opm = _q_pit("opm")
    q_opm = q_opm[q_opm.index.month.isin([3, 6, 9, 12])]
    q_int = _q_pit("interest")
    q_int = q_int[q_int.index.month.isin([3, 6, 9, 12])]
    q_holders = _q_pit("holders", shareholding=True)
    years = int(a_np.dropna().shape[0])
    if ident is None:
        ident = ("BFSI" if gran in BFSI_GRAN else "COMMODITY" if gran in COMMODITY_GRAN else "INDUSTRIAL")
        # a commodity sub-industry is not enough: a price-taker shows it in its margins. Stable margins
        # (5Y operating-margin range < 6pp and no year with profit down > 40%) mean a converter / brand.
        if ident == "COMMODITY" and t in ctx.features.index:
            fx_ = ctx.features.loc[t]
            if pd.notna(fx_.opm_range) and fx_.opm_range < 6 and (pd.isna(fx_.np_drop) or fx_.np_drop > -0.4):
                ident = "INDUSTRIAL"
                note(f"commodity sub-industry but stable margins (5Y range {fx_.opm_range:.0f}pp) -- valued as an "
                     "operating business (converter / brand), not a commodity price-taker")
        # Data-driven cyclicality classifier (PIT-safe: requires an ACTUAL cyclical downturn, not pure upward expansion!)
        if ident == "INDUSTRIAL" and "identity" not in ov:
            _opm_5 = a_opm.dropna().iloc[-5:]
            if len(_opm_5) >= 4:
                _opm_vals = _opm_5.values.astype(float)
                _opm_rng = float(_opm_vals.max() - _opm_vals.min())
                _opm_cv5 = float(_opm_5.std() / max(abs(float(_opm_5.mean())), 1.0))
                _run_max = np.maximum.accumulate(_opm_vals)
                _max_opm_drop = float(np.max(_run_max - _opm_vals))
                _a_np_s = a_np.dropna()
                _np_yoy = (
                    _a_np_s.pct_change(fill_method=None)
                    .where(_a_np_s.shift(1) > 0)
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                    .iloc[-5:]
                )
                _min_np_drop = float(_np_yoy.min()) if len(_np_yoy) else 0.0
                _had_bust = (_min_np_drop <= -0.25) or (_max_opm_drop >= 5.0)
                _roce_5 = a_roce.dropna().iloc[-5:]
                _med_roce_5y = float(_roce_5.median()) / 100.0 if len(_roce_5) >= 3 else np.nan
                _low_roce_cyclical = (not np.isfinite(_med_roce_5y)) or (_med_roce_5y < 0.20)
                if _had_bust and _low_roce_cyclical and (_opm_rng >= 10.0 or _opm_cv5 > 0.25):
                    ident = "COMMODITY"
                    out["auto_cyclical"] = True
                    note(f"auto-classified cyclical/commodity (5Y OPM range {_opm_rng:.1f}pp, max OPM drop -{_max_opm_drop:.1f}pp, "
                         f"CV {_opm_cv5:.2f}, worst PAT {_min_np_drop:+.0%}) -- valued on mid-cycle margins")
                elif _had_bust and not _low_roce_cyclical and (_opm_rng >= 10.0 or _opm_cv5 > 0.25):
                    note(f"high-ROCE franchise (5Y med ROCE {_med_roce_5y:.0%} >= 20%): kept on INDUSTRIAL track despite margin swing")
    if gran in MIXED_GRAN and "identity" not in ov:
        note("Diversified group: may need a mini-SOTP (>10% PAT from a different multiple class) -- "
             "set it via overrides; run as INDUSTRIAL")
    out["identity"] = ident

    # ---- Phase 0 snapshot ------------------------------------------------------
    if hi52 is None or lo52 is None or not (np.isfinite(hi52) and np.isfinite(lo52)):
        mp = ctx.monthly[t].dropna() if t in getattr(ctx.monthly, "columns", []) else pd.Series(dtype=float)
        if pit_cutoff is not None and len(mp):
            mp = mp[mp.index <= pit_cutoff]
        mp = mp[mp.index >= mp.index.max() - pd.DateOffset(months=12)] if len(mp) else mp
        hi52 = float(max(mp.max(), price)) if len(mp) else np.nan
        lo52 = float(min(mp.min(), price)) if len(mp) else np.nan
    hl_mid = (hi52 - lo52) / ((hi52 + lo52) / 2) if np.isfinite(hi52) and np.isfinite(lo52) else np.nan
    from utils import capital_cycle as _cc
    book = float(a_book.iloc[-1]) if len(a_book) else np.nan
    _f_pb = float(f["pb"]) if f is not None and pd.notna(f.get("pb")) else np.nan
    bvps = book / shares if np.isfinite(book) else (price / _f_pb if np.isfinite(_f_pb) and _f_pb > 0 else np.nan)
    margins = (a_np / a_sales).replace([np.inf, -np.inf], np.nan).dropna()
    roe_hist = (a_np * attr / ((a_book + a_book.shift(1)) / 2)).replace([np.inf, -np.inf], np.nan).dropna()
    roe_hist_clean = roe_hist.clip(-0.10, 0.30)  # kills one-off accounting writeback spikes (FEDDERSHOL 711%)
    roce_now = float(a_roce.dropna().iloc[-1]) / 100 if len(a_roce.dropna()) else np.nan
    _cfo_idx = a_cfo.index.intersection(a_np.index)[-3:]
    cfo_pat = float(a_cfo.loc[_cfo_idx].sum() / a_np.loc[_cfo_idx].sum()) if len(_cfo_idx) >= 3 and a_np.loc[_cfo_idx].sum() > 0 else np.nan
    _fcf_s = (a_cfo + a_cfi).dropna()
    _fcf_idx = _fcf_s.index.intersection(a_np.index)[-3:]
    fcf_pat = (float(_fcf_s.loc[_fcf_idx].sum() / a_np.loc[_fcf_idx].sum())
               if len(_fcf_idx) >= 3 and a_np.loc[_fcf_idx].sum() > 0 else np.nan)
    _de_idx = a_borr.index.intersection(a_book.index)
    de = float(a_borr.loc[_de_idx[-1]] / a_book.loc[_de_idx[-1]]) if len(_de_idx) and a_book.loc[_de_idx[-1]] > 0 else np.nan

    # ---- Damodaran Operating Normalization (OPM -> EBITDA -> EBIT -> NOPAT -> Clean EPS) ----
    ebitda_ttm = np.nan
    if len(q_op) >= 4:
        _qop_idx = q_op.index[-4:]
        if (_qop_idx[-1] - _qop_idx[0]).days <= 395:
            ebitda_ttm = float(q_op.iloc[-4:].sum())
    if not np.isfinite(ebitda_ttm) and len(a_op):
        ebitda_ttm = float(a_op.iloc[-1])
    if not np.isfinite(ebitda_ttm) and np.isfinite(ttm_sales) and len(a_opm):
        ebitda_ttm = ttm_sales * float(a_opm.iloc[-1]) / 100.0
    int_ttm = float(q_int.iloc[-4:].sum()) if len(q_int) >= 4 else (float(a_int.iloc[-1]) if len(a_int) else 0.0)
    dep_last = float(a_dep.iloc[-1]) if len(a_dep) else 0.0
    borr_last = float(a_borr.iloc[-1]) if len(a_borr) else 0.0
    inv_last = float(a_inv.iloc[-1]) if len(a_inv) else 0.0
    cwip_last = float(a_cwip.iloc[-1]) if len(a_cwip) else 0.0
    fa_last = float(a_fa.iloc[-1]) if len(a_fa) else np.nan
    fa_int = float(fa_last / ttm_sales) if (np.isfinite(fa_last) and np.isfinite(ttm_sales) and ttm_sales > 0) else np.nan

    # Holding-company scope guard: when passive investments exceed 50% of market cap (with low debt),
    # operating EPS x PE is invalid (e.g. GANGESSECU) — route cleanly to OUT OF SCOPE instead of distorting FV.
    mcap_cr_val = mcap / 1e7 if (np.isfinite(mcap) and mcap > 0) else np.nan
    if ident != "BFSI" and np.isfinite(mcap_cr_val) and mcap_cr_val > 0 and inv_last > 0.50 * mcap_cr_val and borr_last < 0.25 * inv_last:
        return {**out, "status": "OUT OF SCOPE",
                "reason": f"holding company / passive investments ({inv_last / mcap_cr_val:.0%} of market cap) -- operating EPS x PE invalid"}

    # Display-only Earnings-Quality Cliff diagnostic (F3_Cliff: zero DCF/rating mutation)
    # Strictly align P&L (np), Cash Flow (cfo), and FY-aligned BS (book + borrowings) on their latest common FY date.
    _acc_idx = a_np.dropna().index.intersection(a_cfo.dropna().index).intersection(a_book_fy.dropna().index)
    if ident != "BFSI" and len(_acc_idx):
        _acc_dt = _acc_idx[-1]
        _bk_acc = float(a_book_fy.loc[_acc_dt])
        _br_acc = float(a_borr_fy.loc[_acc_dt]) if (_acc_dt in a_borr_fy.index and np.isfinite(a_borr_fy.loc[_acc_dt])) else 0.0
        _ta_acc = _bk_acc + max(_br_acc, 0.0)
        accrual_ratio = float((float(a_np.loc[_acc_dt]) - float(a_cfo.loc[_acc_dt])) / _ta_acc) if (np.isfinite(_ta_acc) and _ta_acc > 0) else np.nan
    else:
        accrual_ratio = np.nan
    earnings_quality_cliff = bool(
        ident != "BFSI" and (
            (np.isfinite(cfo_pat) and cfo_pat < 0.65)
            or (np.isfinite(accrual_ratio) and accrual_ratio > 0.05)
        )
    )

    # 3Y median effective tax rate (clamped 18%-30% to ignore deferred-tax windfalls)
    _tx_idx = a_np.index.intersection(a_pbt.index)[-3:]
    _tx_vals = [1.0 - float(a_np.loc[i] / a_pbt.loc[i]) for i in _tx_idx if a_pbt.loc[i] > 0 and a_np.loc[i] > 0]
    tax_eff = float(np.clip(np.median(_tx_vals), 0.18, 0.30)) if _tx_vals else (0.21 if us else 0.25)
    beta_raw = float(f["beta"]) if (f is not None and "beta" in f and pd.notna(f.get("beta"))) else np.nan

    roic_info = _cc.compute_roic_wacc(
        mcap_cr=mcap / 1e7, book_cr=book, borr_cr=borr_last, inv_cr=inv_last, cwip_cr=cwip_last,
        ebitda_ttm=ebitda_ttm, dep_last=dep_last, int_ttm=int_ttm, tax_eff=tax_eff, beta_raw=beta_raw, us=us,
    )
    capex_info = _cc.compute_stock_capex_profile(a_fa, a_cwip, a_roce, roic_info["roic_op"], cfo_pat)
    roic_op = roic_info["roic_op"]
    roce_eff = roic_op if (ident != "BFSI" and np.isfinite(roic_op) and roic_op > 0) else roce_now
    iroic_3y = (
        _cc.compute_incremental_roic(a_op, a_dep, a_fa_fy, a_cwip_fy, a_book_fy, a_borr_fy, a_inv_fy, tax_eff=tax_eff)
        if ident != "BFSI" else np.nan
    )

    # Strictly PIT Quantitative Pivot Stage classifier (Non-BFSI only; empirical PBO=0.00 on clean Stage 2/3)
    pivot_stage = ""
    if ident != "BFSI":
        _opm_s = a_opm.dropna() / 100.0
        if len(_opm_s) >= 3:
            _opm_now = float(_opm_s.iloc[-1])
            _opm_prev = _opm_s.iloc[:-1].iloc[-5:]
            _opm_5y_med = float(_opm_prev.median()) if len(_opm_prev) else np.nan
            _opm_5y_max_prev = float(_opm_prev.max()) if len(_opm_prev) else np.nan
            _opm_1y_chg = float(_opm_s.iloc[-1] - _opm_s.iloc[-2]) if len(_opm_s) >= 2 else np.nan
            _opm_3y_chg = float(_opm_s.iloc[-1] - _opm_s.iloc[-4]) if len(_opm_s) >= 4 else np.nan
            _roce_s = a_roce.dropna() / 100.0
            _roce_a_now = float(_roce_s.iloc[-1]) if len(_roce_s) else np.nan
            _roce_3y_chg = float(_roce_s.iloc[-1] - _roce_s.iloc[-4]) if len(_roce_s) >= 4 else np.nan
            _fa_cwip = a_fa_fy.add(a_cwip_fy.reindex(a_fa_fy.index).fillna(0.0), fill_value=np.nan).dropna()
            _fa_mult_3y = (
                float(_fa_cwip.iloc[-1] / _fa_cwip.iloc[-4])
                if (len(_fa_cwip) >= 4 and float(_fa_cwip.iloc[-4]) > 0) else np.nan
            )
            _sal_s = a_sales.dropna()
            _s_1y = float(_sal_s.iloc[-1] / _sal_s.iloc[-2] - 1.0) if (len(_sal_s) >= 2 and float(_sal_s.iloc[-2]) > 0) else np.nan
            _s_3y = (
                float((_sal_s.iloc[-1] / _sal_s.iloc[-4]) ** (1.0 / 3.0) - 1.0)
                if (len(_sal_s) >= 4 and float(_sal_s.iloc[-4]) > 0 and float(_sal_s.iloc[-1]) > 0) else np.nan
            )

            _is_4b = bool(
                np.isfinite(_opm_now) and np.isfinite(_opm_5y_max_prev) and (_opm_now < _opm_5y_max_prev - 0.02)
                and (earnings_quality_cliff or (np.isfinite(_roce_3y_chg) and _roce_3y_chg <= -0.03))
            )
            _is_s3 = bool(
                (not _is_4b) and np.isfinite(_opm_now) and np.isfinite(_opm_5y_med) and _opm_5y_med > 0
                and ((_opm_now - _opm_5y_med >= 0.04) or (_opm_now / _opm_5y_med >= 1.35))
                and (np.isfinite(_opm_5y_max_prev) and _opm_now >= _opm_5y_max_prev)
                and ((np.isfinite(_roce_a_now) and _roce_a_now >= 0.18) or (np.isfinite(_roce_3y_chg) and _roce_3y_chg >= 0.03))
            )
            _is_s2 = bool(
                (not _is_4b) and (not _is_s3) and np.isfinite(_opm_now) and np.isfinite(_opm_5y_med) and _opm_5y_med > 0
                and ((_opm_now - _opm_5y_med >= 0.015) or (_opm_now / _opm_5y_med >= 1.20))
                and (np.isfinite(_opm_1y_chg) and _opm_1y_chg > 0)
                and (not np.isfinite(_roce_3y_chg) or _roce_3y_chg >= 0)
            )
            _is_s1 = bool(
                (not _is_4b) and (not _is_s3) and (not _is_s2)
                and np.isfinite(_fa_mult_3y) and _fa_mult_3y >= 1.50
                and (np.isfinite(_roce_a_now) and _roce_a_now >= 0.10)
                and (not np.isfinite(_opm_1y_chg) or _opm_1y_chg >= -0.02)
            )
            _is_4a = bool(
                (not _is_4b) and (not _is_s3) and (not _is_s2) and (not _is_s1)
                and np.isfinite(_opm_3y_chg) and abs(_opm_3y_chg) < 0.015
                and np.isfinite(_opm_now) and _opm_now >= 0.18
                and np.isfinite(_s_1y) and np.isfinite(_s_3y) and (_s_1y < _s_3y - 0.05)
            )
            if _is_s3:
                pivot_stage = "Stage_3_Breakout"
            elif _is_s2:
                pivot_stage = "Stage_2_Inflection"
            elif _is_s1:
                pivot_stage = "Stage_1_Capex_JCurve"
            elif _is_4b:
                pivot_stage = "Stage_4B_Rollover_Trap"
            elif _is_4a:
                pivot_stage = "Stage_4A_Plateau"

    clean_pivot = bool(
        ident == "INDUSTRIAL"
        and pivot_stage in ("Stage_2_Inflection", "Stage_3_Breakout")
        and np.isfinite(iroic_3y) and np.isfinite(roic_op) and iroic_3y > roic_op
    )
    pivot_cash_flag = (
        "YELLOW_FLAG" if (earnings_quality_cliff and pivot_stage in ("Stage_2_Inflection", "Stage_3_Breakout"))
        else ("RED_TRAP" if (earnings_quality_cliff and pivot_stage == "Stage_4B_Rollover_Trap")
              else ("WATCH" if earnings_quality_cliff else ""))
    )

    # Clean normalized EPS (operating EBIT minus current run-rate interest, after normal tax)
    # Prevents one-off other_income/demerger spikes AND reflects post-IPO debt cuts (THELEELA)
    clean_np_ttm = roic_info["clean_np_ttm"]
    clean_eps = (clean_np_ttm * attr / shares) if (ident != "BFSI" and np.isfinite(clean_np_ttm) and clean_np_ttm > 0) else ttm_eps
    oneoff_gap = abs(ttm_np - clean_np_ttm) / max(abs(ttm_np), 1.0) if (ident != "BFSI" and np.isfinite(clean_np_ttm)) else 0.0
    if ident != "BFSI" and np.isfinite(clean_np_ttm) and clean_np_ttm > 0 and oneoff_gap > 0.35:
        note(f"operating normalization: clean operating profit ({clean_np_ttm:.0f} Cr) differs {oneoff_gap:.0%} from reported TTM PAT ({ttm_np:.0f} Cr) -- non-operating / interest shift isolated")

    # Select Native Valuation Track (4 tracks) — 3Y-median dep/op prevents 1Y EBITDA troughs from hijacking P/E stocks
    _dep_eb_idx = a_dep.index.intersection(a_op.index)[-3:]
    _dep_eb_vals = [float(a_dep.loc[i] / a_op.loc[i]) for i in _dep_eb_idx if a_op.loc[i] > 0 and a_dep.loc[i] > 0]
    dep_eb_ratio = (
        float(np.median(_dep_eb_vals)) if len(_dep_eb_vals) >= 2
        else (float(dep_last / ebitda_ttm) if (dep_last > 0 and np.isfinite(ebitda_ttm) and ebitda_ttm > 0) else 0.0)
    )
    if ident == "BFSI":
        track = "BFSI_EXCESS_RETURN"
    elif ident == "COMMODITY":
        track = "CYCLICAL_MIDCYCLE"
    elif (
        np.isfinite(ebitda_ttm) and ebitda_ttm > 0 and (
            gran in EV_EBITDA_GRAN
            or (np.isfinite(fa_int) and fa_int >= 0.85)
            or dep_eb_ratio >= 0.38
        )
    ):
        track = "CAPEX_EV_EBITDA"
    else:
        track = "COMPOUNDER_2STAGE"
    out["track"] = track

    # Causal V3-Cycle & Capital-Cycle lookup (never leak live 2026 pulse into as_of runs unless pit_ctx built it!)
    _use_cycle = (pit_cutoff is None) or (getattr(ctx, "pit_as_of", None) is not None)
    v3_info = (ctx.pulse.get(gran, {}) if (_use_cycle and getattr(ctx, "pulse", None)) else {}) or {}
    v3_state = str(v3_info.get("v3_state", "UNKNOWN") or "UNKNOWN")
    v3_crash_shield = bool(v3_info.get("v3_crash_shield", False))
    cap_sec_info = (ctx.cap_cycle.get(gran, {}) if (_use_cycle and getattr(ctx, "cap_cycle", None)) else {}) or {}
    cap_cycle_state = str(cap_sec_info.get("cap_cycle_state", "NEUTRAL") or "NEUTRAL")
    out["v3_cycle"] = dict(state=v3_state, crash_shield=v3_crash_shield,
                           b50=v3_info.get("b50", np.nan), b200=v3_info.get("b200", np.nan),
                           mkt_regime=v3_info.get("mkt_regime", ""), throttle_pct=v3_info.get("throttle_pct", np.nan))
    out["capital_cycle"] = {**cap_sec_info, **capex_info, "cap_cycle_state": cap_cycle_state}

    spot_pe = price / ttm_eps
    spot_pe_clean = price / clean_eps if (np.isfinite(clean_eps) and clean_eps > 0) else spot_pe
    spot_pb = price / bvps if np.isfinite(bvps) and bvps > 0 else np.nan
    out["snapshot"] = dict(price=price, shares_cr=shares, mcap_cr=mcap / 1e7, ttm_eps=ttm_eps, clean_eps=clean_eps,
                           ttm_np_cr=ttm_np, ttm_sales_cr=ttm_sales, ebitda_ttm_cr=ebitda_ttm,
                           bvps=bvps, spot_pe=spot_pe, spot_pe_clean=spot_pe_clean, spot_pb=spot_pb,
                           ev_ebitda=roic_info["ev_ebitda"], roce=roce_now, roic_op=roic_op,
                           ke=roic_info["ke"], wacc=roic_info["wacc"],
                           cfo_pat_3y=cfo_pat, fcf_pat_3y=fcf_pat, de=de, hi52=hi52, lo52=lo52, hl_mid=hl_mid,
                           years=years, quarters=int(len(q_np)),
                           sales_cagr3=_cagr(a_sales, 3), sales_cagr5=_cagr(a_sales, 5),
                           np_cagr3=_cagr(a_np, 3), margin_ttm=ttm_np / ttm_sales if ttm_sales else np.nan,
                           opm_ttm=(ebitda_ttm / ttm_sales) if (np.isfinite(ebitda_ttm) and np.isfinite(ttm_sales) and ttm_sales > 0) else np.nan,
                           cwip_fa=capex_info["cwip_fa"])

    # ---- own multiple history (positive-earnings months) --------------------------
    own = pd.Series(dtype=float)
    a_sh = A("shares_cr")
    if t in getattr(ctx.monthly, "columns", []) and years:
        px = ctx.monthly[t].dropna()
        if pit_cutoff is not None and len(px):
            px = px[px.index <= pit_cutoff]
        px = px[px.index >= px.index.max() - pd.DateOffset(years=5)] if len(px) else px
        if ident == "BFSI":
            src = a_book
        elif ident == "COMMODITY" and len(margins) >= 3:
            src = a_sales * float(margins.median())        # normalized (mid-cycle) earnings, not spot
        else:
            src = a_np
        avail = pd.Series(src.values, index=src.index + pd.Timedelta(days=60)).sort_index()
        if len(a_sh) >= 2:
            sh_avail = pd.Series(a_sh.values, index=a_sh.index + pd.Timedelta(days=60)).sort_index()
            sh_m = sh_avail.reindex(px.index, method="ffill").fillna(shares)
            sh_m = sh_m.where(sh_m > 0, shares)
        else:
            sh_m = shares
        lever_m = avail.reindex(px.index, method="ffill") * (1.0 if ident == "BFSI" else attr) / sh_m
        own = (px / lever_m)[lever_m > 0].dropna()
    # ---- peers: same BUSINESS MODEL (nearest neighbours on margin, ROCE, capital intensity, growth) --------
    col = "pb" if ident == "BFSI" else "pe"
    cap_ = 60 if col == "pb" else 400
    peer_list, peer_fit = business_peers(ctx, t, ident, with_fit=True)
    out["peer_fit"] = peer_fit
    if peer_list:
        pool = ctx.funda.loc[[x for x in peer_list if x in ctx.funda.index]]
    else:
        pool = ctx.funda[(ctx.funda.sector_granular == gran) & (ctx.funda.index != t)] if gran else ctx.funda.iloc[:0]
        note("business-model peers unavailable -- peer anchor falls back to the sub-industry")
    peer_vals = _peer_col(ctx, pool.index, col)
    peer_vals = peer_vals[(peer_vals > 0) & (peer_vals < cap_)]
    sec_vals = _peer_col(ctx, ctx.funda.index[ctx.funda.sector == out["sector"]], col)
    sec_vals = sec_vals[(sec_vals > 0) & (sec_vals < cap_)]
    peer_med = float(peer_vals.median()) if len(peer_vals) >= 3 else (float(sec_vals.median()) if len(sec_vals) >= 3 else np.nan)
    # v4.1 cap uses the "applicable-sector median" -- the business-model peer set, not the broad sector
    sector_med = peer_med if np.isfinite(peer_med) else (float(sec_vals.median()) if len(sec_vals) >= 3 else np.nan)
    out["peers"] = [x.replace(".NS", "") for x in pool.index[:8]]
    if len(peer_vals) < 3:
        note(f"fewer than 3 usable peers -- peer anchor uses the {out['sector']} sector median")
    # own history: drop multiples on near-zero earnings (they are not "positive-earnings periods" in any
    # useful sense and fake a high own median) -- above max(150x, 4x peers) for PE, max(15x, 4x) for P/B
    if len(own) and np.isfinite(peer_med):
        own = own[own <= max(15.0 if col == "pb" else 150.0, 4 * peer_med)]
    own_med = float(own.median()) if len(own) >= 12 else np.nan
    own_p10 = float(own.quantile(0.10)) if len(own) >= 12 else np.nan
    own_min = float(own.min()) if len(own) >= 12 else np.nan

    # ---- confidence ----------------------------------------------------------------
    conf = "MEDIUM" if (years >= 5 and len(own) >= 36 and len(peer_vals) >= 5 and len(q_np) >= 8) else "LOW"
    conf = str(ov.get("confidence", conf)).upper()
    widen = 1.25 if conf == "LOW" else 1.10 if conf == "MEDIUM" else 1.0
    out["confidence"] = conf

    # ---- 1C probability scorecard (numeric rows only) -------------------------------
    sc = {}
    pro = _q_pit("promoters", shareholding=True)
    d = yoy_change_aligned(pro)
    if np.isfinite(d):
        sc["Promoter trend (4Q)"] = (1 if d >= 1 else -1 if d <= -2 else 0, f"{d:+.1f} pp")
    _fii_q, _dii_q = _q_pit("fii", shareholding=True), _q_pit("dii", shareholding=True)
    _inst_idx = _fii_q.index.union(_dii_q.index)
    _fii_a, _dii_a = _fii_q.reindex(_inst_idx), _dii_q.reindex(_inst_idx)
    inst = (_fii_a + _dii_a).where(_fii_a.notna() & _dii_a.notna())
    d = yoy_change_aligned(inst)
    if np.isfinite(d):
        sc["FII+DII trend (4Q)"] = (1 if d >= 2 else -1 if d <= -2 else 0, f"{d:+.1f} pp")
    yoy_pairs = []
    for dt_q, cur_v in zip(q_np.index[-4:], q_np.iloc[-4:].values):
        target = pd.Timestamp(dt_q) - pd.DateOffset(years=1)
        diffs = np.abs((q_np.index - target).days)
        j = int(np.argmin(diffs))
        if diffs[j] <= 45 and q_np.iloc[j] != 0:
            yoy_pairs.append((cur_v - q_np.iloc[j]) / abs(q_np.iloc[j]))
    if len(yoy_pairs) == 4:
        yoy = np.array(yoy_pairs, dtype=float)
        hits = int((yoy > 0).sum())
        s = 1 if hits >= 3 else -1 if hits <= 1 else 0
        if (yoy < -0.5).any():
            s = min(s, 0)
        sc["Quarterly execution"] = (s, f"{hits}/4 quarters with YoY profit growth (basis: same quarter last "
                                        f"year, no estimates available){'; catastrophic miss caps at 0' if (yoy < -0.5).any() else ''}")
    if ident != "BFSI" and np.isfinite(fcf_pat):
        if capex_info["cwip_inflect"] and fcf_pat < 0 and (not np.isfinite(cfo_pat) or cfo_pat >= 0.70):
            s = 0
            sc["FCF quality (3y)"] = (s, f"FCF/PAT {fcf_pat:.2f}, CFO/PAT {cfo_pat:.2f} -- productive CWIP expansion (0, not -1)")
        else:
            s = 1 if fcf_pat >= 0.5 else (0 if (fcf_pat < 0 and np.isfinite(cfo_pat) and cfo_pat >= 0.8) else -1 if fcf_pat < 0 else 0)
            sc["FCF quality (3y)"] = (s, f"FCF/PAT {fcf_pat:.2f}, CFO/PAT {cfo_pat:.2f}"
                                        + (" -- negative FCF with strong CFO read as growth capex (0, not -1)" if s == 0 and fcf_pat < 0 else ""))
    if ident != "BFSI" and capex_info["inv_trap"]:
        sc["Capital discipline"] = (-1, f"Gross block +{capex_info['cap_g_1y']:.0%} while ROCE fell {capex_info['d_roce_1y']:+.1f}pp")
    if ident != "BFSI" and np.isfinite(de):
        sc["Balance sheet D/E"] = (1 if de <= 0.5 else -1 if de > 1.5 else 0, f"D/E {de:.2f}")
    nn_cur, d_nn_yoy, gn_cur, d_gn_yoy = np.nan, 0.0, np.nan, 0.0
    if ident == "BFSI":
        q_nnpa = _q_pit("nnpa")
        q_gnpa = _q_pit("gnpa")
        q_cet1 = _q_pit("cet1")
        if len(q_nnpa):
            nn_cur = float(q_nnpa.iloc[-1])
            nn_yoy = yoy_change_aligned(q_nnpa)
            d_nn_yoy = nn_yoy if np.isfinite(nn_yoy) else 0.0
            s_aq = 1 if (nn_cur <= 1.0 and d_nn_yoy <= 0.15) else -1 if (nn_cur >= 2.5 or d_nn_yoy >= 0.5) else 0
            sc["Asset quality"] = (s_aq, f"Net NPA {nn_cur:.2f}%" + (f" ({d_nn_yoy:+.2f} pp YoY)" if np.isfinite(nn_yoy) else ""))
        elif len(q_gnpa):
            gn_cur = float(q_gnpa.iloc[-1])
            gn_yoy = yoy_change_aligned(q_gnpa)
            d_gn_yoy = gn_yoy if np.isfinite(gn_yoy) else 0.0
            s_aq = 1 if (gn_cur <= 2.5 and d_gn_yoy <= 0.25) else -1 if (gn_cur >= 5.0 or d_gn_yoy >= 0.5) else 0
            sc["Asset quality"] = (s_aq, f"Gross NPA {gn_cur:.2f}%" + (f" ({d_gn_yoy:+.2f} pp YoY)" if np.isfinite(gn_yoy) else ""))
        else:
            sc["Asset quality"] = (0, "NOT SCORED (no numeric feed) -- 0")
        if len(q_cet1):
            c1 = float(q_cet1.iloc[-1])
            if 0 < c1 < 1.5:  # fix Screener decimal CET1/CRAR bug (e.g. UJJIVANSFB 0.22 -> 22.0%)
                c1 *= 100.0
            sc["Capital adequacy"] = (1 if c1 >= 12.0 else -1 if c1 < 9.5 else 0, f"CET1/CRAR {c1:.2f}%")
        else:
            sc["Capital adequacy"] = (0, "NOT SCORED (no numeric feed) -- 0")
        sc["Funding & liquidity"] = (0, "NOT SCORED (no numeric feed) -- 0")
    for row in ("Guidance record", "CEO/MD change", "CFO change", "Governance (ledger)", "Pledge"):
        sc[row] = (0, "NOT SCORED (no numeric feed) -- 0")
    total = sum(v[0] for v in sc.values())
    scored_n = sum(1 for v in sc.values() if not str(v[1]).startswith("NOT SCORED"))
    if "Promoter trend (4Q)" not in sc and "FII+DII trend (4Q)" not in sc and 0 < scored_n < 5:
        total_r = int(np.clip(np.rint(total * 5.0 / scored_n), -5, 5))
        note(f"1C scorecard scaled {total:+d} across {scored_n}/5 numeric rows -> {total_r:+d} for probability lookup")
    else:
        total_r = int(np.trunc(total))                    # rounds toward zero
    p = next(pr for cut, pr in PROB_MAP if total_r >= cut)
    pb, pbase, pbu = [x / 100 for x in p]
    adj_b, adj_u = _ov(ov, "p_bear_pp", 0.0), _ov(ov, "p_bull_pp", 0.0)
    adj_b, adj_u = float(np.clip(adj_b, -20, 20)) / 100, float(np.clip(adj_u, -20, 20)) / 100
    if adj_b or adj_u:
        pb, pbu = max(pb + adj_b, 0.02), max(pbu + adj_u, 0.02)
        pbase = max(1 - pb - pbu, 0.05)
        s_ = pb + pbase + pbu
        pb, pbase, pbu = pb / s_, pbase / s_, pbu / s_
        note(f"event adjustment p_bear {adj_b * 100:+.0f}pp / p_bull {adj_u * 100:+.0f}pp ({ov.get('event_note', 'override')})")
    probs = (pb, pbase, pbu)
    out["scorecard"] = {k: {"score": v[0], "evidence": v[1]} for k, v in sc.items()}
    out["score_total"], out["score_prob_key"], out["probs"] = total, total_r, probs

    # ---- Phase 1 scenarios (v5.0: Recency + 2nd-Derivative PIT Qtr + Operating Normalization) ----
    g_hist = a_sales.pct_change(fill_method=None).where(a_sales.shift(1) > 0).dropna().iloc[-5:]
    ttm_yoy = np.nan
    if np.isfinite(ttm_sales) and len(q_sales) >= 8:
        prev4_vals = []
        for dt_q in q_sales.index[-4:]:
            target = pd.Timestamp(dt_q) - pd.DateOffset(years=1)
            diffs = np.abs((q_sales.index - target).days)
            j = int(np.argmin(diffs))
            if diffs[j] <= 45:
                prev4_vals.append(float(q_sales.iloc[j]))
        if len(prev4_vals) == 4 and sum(prev4_vals) > 0:
            ttm_yoy = float(ttm_sales / sum(prev4_vals) - 1)

    # Latest 2-quarter PIT YoY sales, latest Q PAT YoY, and 2Q OPM YoY shift (2nd derivative!)
    def _q_yoy_list(s_: pd.Series, k: int = 2) -> list[float]:
        res_ = []
        if len(s_) < 5:
            return res_
        for dt_q, cur_v in zip(s_.index[-k:], s_.iloc[-k:].values):
            target = pd.Timestamp(dt_q) - pd.DateOffset(years=1)
            diffs = np.abs((s_.index - target).days)
            j = int(np.argmin(diffs))
            if diffs[j] <= 45 and s_.iloc[j] > 0:
                res_.append(float(cur_v / s_.iloc[j] - 1.0))
        return res_

    def _q_diff_list(s_: pd.Series, k: int = 2) -> list[float]:
        res_ = []
        if len(s_) < 5:
            return res_
        for dt_q, cur_v in zip(s_.index[-k:], s_.iloc[-k:].values):
            target = pd.Timestamp(dt_q) - pd.DateOffset(years=1)
            diffs = np.abs((s_.index - target).days)
            j = int(np.argmin(diffs))
            if diffs[j] <= 45 and np.isfinite(s_.iloc[j]):
                res_.append(float(cur_v - s_.iloc[j]))
        return res_

    q2_s_list = _q_yoy_list(q_sales, 2)
    q2_sales_yoy = float(np.mean(q2_s_list)) if q2_s_list else np.nan
    q1_p_list = _q_yoy_list(q_np, 1)
    q_pat_yoy = q1_p_list[-1] if q1_p_list else np.nan
    q2_p_list = _q_yoy_list(q_np, 2)
    confirmed_2q_pat_fall = bool(len(q2_p_list) == 2 and q2_p_list[0] <= 0.0 and q2_p_list[1] <= 0.0)
    q2_opm_d_list = _q_diff_list(q_opm, 2)
    q_d_opm = float(np.mean(q2_opm_d_list)) if q2_opm_d_list else np.nan

    # Institutional 2Q flow & retail crowding
    fii_dii_chg_2q = float(inst.iloc[-1] - inst.iloc[-3]) if len(inst) >= 3 else np.nan
    fii_dii_chg_1q = float(inst.iloc[-1] - inst.iloc[-2]) if len(inst) >= 2 else np.nan
    holders_chg_1q = (float(q_holders.iloc[-1] / q_holders.iloc[-2] - 1.0)
                      if len(q_holders) >= 2 and q_holders.iloc[-2] > 0 else np.nan)
    qtr_ei = bool(
        np.isfinite(q2_sales_yoy) and q2_sales_yoy >= 0.15
        and np.isfinite(q_pat_yoy) and q_pat_yoy >= 0.20
        and (not np.isfinite(q_d_opm) or q_d_opm >= -0.5)
    )

    cagr3_s, cagr5_s = _cagr(a_sales, 3), _cagr(a_sales, 5)
    # Deceleration clamp (fixes TRENT/APTUS): if latest 2 quarters slowed below 70% of 3Y CAGR, weight recent reality
    decel_sharp = bool(np.isfinite(q2_sales_yoy) and np.isfinite(cagr3_s) and cagr3_s > 0.12 and q2_sales_yoy < 0.70 * cagr3_s)
    if decel_sharp:
        parts = [(0.55, q2_sales_yoy), (0.25, ttm_yoy), (0.20, cagr3_s)]
        note(f"growth deceleration clamp: 2Q sales YoY ({q2_sales_yoy:.0%}) well below 3Y CAGR ({cagr3_s:.0%}) -- weighted to recent run-rate")
    elif qtr_ei:
        parts = [(0.35, q2_sales_yoy), (0.30, ttm_yoy), (0.25, cagr3_s), (0.10, cagr5_s)]
    else:
        parts = [(0.45, ttm_yoy), (0.30, cagr3_s), (0.25, cagr5_s)]
    parts = [(wt, v) for wt, v in parts if np.isfinite(v)]
    base_g = sum(wt * v for wt, v in parts) / sum(wt for wt, _ in parts) if parts else 0.08
    if capex_info["inv_trap"] and np.isfinite(q2_sales_yoy):
        base_g = min(base_g, max(q2_sales_yoy, 0.05))
    # Cap growth conservatively at 30% unless elite ROIC + cash conversion
    g_cap_hi = 0.35 if (np.isfinite(roce_eff) and roce_eff >= 0.25 and (not np.isfinite(cfo_pat) or cfo_pat >= 0.80)) else 0.28
    base_g = float(np.clip(base_g, -0.05, g_cap_hi))
    sd_g = float(np.clip((g_hist.quantile(0.75) - g_hist.quantile(0.25)) / 1.35, 0.035, 0.12)) if len(g_hist) >= 3 else 0.065
    sd_g = sd_g / np.sqrt(3)
    g = {"bear": float(np.clip(base_g - sd_g, -0.15, base_g - 0.02)), "base": base_g,
         "bull": float(np.clip(base_g + sd_g, base_g + 0.02, 0.42))}
    for s in g:
        g[s] = _ov(ov, f"g_{s}", g[s])

    if len(q_sales) >= 4 and len(q_np) >= 4:
        _rn, _rs = q_np.rolling(4).sum(), q_sales.rolling(4).sum()
        _span_n = pd.Series(q_np.index, index=q_np.index).diff(3).dt.days
        _span_s = pd.Series(q_sales.index, index=q_sales.index).diff(3).dt.days
        q_marg = (_rn.where(_span_n <= 395) / _rs.where(_span_s <= 395)).dropna()
    else:
        q_marg = pd.Series(dtype=float)

    # Clean Operating-Margin (OPM) history -> Clean Net Margin (kills NRBBEARING/NAUKRI/RAYMONDLSL spikes & fixes THELEELA debt cut!)
    opm_hist_a = (a_opm / 100.0).dropna().iloc[-6:] if len(a_opm.dropna()) else pd.Series(dtype=float)
    opm_hist_q = (q_opm / 100.0).dropna().iloc[-12:] if len(q_opm.dropna()) else pd.Series(dtype=float)
    opm_ttm_val = float(ebitda_ttm / ttm_sales) if (np.isfinite(ebitda_ttm) and np.isfinite(ttm_sales) and ttm_sales > 0) else np.nan
    dep_sales_ratio = float(dep_last / ttm_sales) if (np.isfinite(ttm_sales) and ttm_sales > 0) else 0.0
    int_sales_ratio = float(int_ttm / ttm_sales) if (np.isfinite(ttm_sales) and ttm_sales > 0) else 0.0

    def _opm_to_clean_nm(opm_val: float) -> float:
        return (opm_val - dep_sales_ratio - int_sales_ratio) * (1.0 - tax_eff)

    m_ttm_raw = ttm_np / ttm_sales if ttm_sales and ttm_sales > 0 else np.nan
    m_ttm_clean = _opm_to_clean_nm(opm_ttm_val) if np.isfinite(opm_ttm_val) else m_ttm_raw
    m_ttm = m_ttm_clean if (ident != "BFSI" and np.isfinite(m_ttm_clean) and m_ttm_clean > 0) else m_ttm_raw

    # Winsorized operating-margin derived net margins (never raw np/sales max!)
    if ident != "BFSI" and len(opm_hist_a) >= 3 and np.isfinite(ttm_sales) and ttm_sales > 0:
        clean_hist_m = opm_hist_a.apply(_opm_to_clean_nm)
        clean_hist_m = clean_hist_m.clip(lower=-0.50, upper=0.60)
        hist_m = clean_hist_m
    else:
        hist_m = margins.iloc[-6:].clip(lower=-0.50, upper=0.60)
    all_m = pd.concat([hist_m, q_marg.clip(-0.50, 0.60)]) if len(q_marg) else hist_m
    worst = float(all_m.quantile(0.10)) if len(all_m) >= 4 else (float(all_m.min()) if len(all_m) else np.nan)

    lever, path_note = {}, ""
    roe = {}
    ev_ebitda_mode = (track == "CAPEX_EV_EBITDA")
    ebitda_ps_path = {}
    ebitda_bridge_ratio = 1.0

    if ident == "BFSI":
        roe_ttm = ttm_np * attr / book if np.isfinite(book) and book > 0 else np.nan
        if np.isfinite(roe_ttm):
            roe_ttm = float(np.clip(roe_ttm, -0.10, 0.30))
        rh = roe_hist_clean.iloc[-5:]
        roe_3y_med = float(rh.iloc[-3:].median()) if len(rh) >= 3 else (float(rh.median()) if len(rh) else roe_ttm)
        # Credit-cost stress haircut from GNPA/NNPA (pristine banks <1% NNPA get zero penalty!)
        stress_cut = 0.0
        if np.isfinite(nn_cur):
            stress_cut += 0.015 * max(nn_cur - 1.0, 0.0) + 0.04 * max(d_nn_yoy - 0.15, 0.0)
        elif np.isfinite(gn_cur):
            stress_cut += 0.008 * max(gn_cur - 3.0, 0.0) + 0.02 * max(d_gn_yoy - 0.25, 0.0)
        elif np.isfinite(fii_dii_chg_2q) and fii_dii_chg_2q <= -2.0:
            stress_cut += 0.005
        if stress_cut > 0:
            note(f"BFSI credit-stress haircut: -{stress_cut * 100:.1f}pp on sustainable ROE from NPA elevation")
        base_roe = (0.55 * roe_ttm + 0.45 * roe_3y_med - stress_cut) if (np.isfinite(roe_ttm) and np.isfinite(roe_3y_med)) else (roe_ttm - stress_cut)
        base_roe = float(np.clip(base_roe, 0.04, 0.26))
        roe_sd = float(np.clip(rh.std() if len(rh) >= 3 else 0.03, 0.018, 0.055))
        bear_lo = min(0.03, base_roe)
        bear_hi = max(bear_lo, base_roe - 0.015)
        bear_roe = float(np.clip(base_roe - 1.15 * roe_sd - (0.02 if v3_state == "HARD_EXIT" else 0.0), bear_lo, bear_hi))
        bull_hi = min(0.28, base_roe + 0.07)
        bull_lo = min(bull_hi, base_roe + 0.015)
        bull_roe = float(np.clip(base_roe + 1.10 * roe_sd, bull_lo, bull_hi))
        roe = {"bear": _ov(ov, "roe_bear", bear_roe), "base": _ov(ov, "roe_base", base_roe),
               "bull": _ov(ov, "roe_bull", bull_roe)}
        pay = float(np.clip((a_pay.dropna().iloc[-5:].median() / 100.0) if len(a_pay.dropna()) else 0.15, 0.0, 0.60))
        for s in roe:
            b_, path = bvps, []
            for _h in H:
                b_ = b_ * (1 + roe[s] * (1 - pay))
                path.append(b_)
            lever[s] = path
        out["scenario_inputs"] = {"ROE": roe, "payout": pay, "BVPS0": bvps, "credit_stress_cut": stress_cut}
        path_note = "BFSI Excess-Return: BVPS compounds at credit-adjusted sustainable ROE (winsorized <=30%)"
    elif ev_ebitda_mode:
        # Track B: Asset-Heavy / Capex-Wave / Hotels / Telecom -> Bridged EBITDA/share path!
        opm_med = float(opm_hist_a.median()) if len(opm_hist_a) >= 3 else opm_ttm_val
        opm_p10 = float(opm_hist_a.quantile(0.15)) if len(opm_hist_a) >= 3 else opm_ttm_val * 0.82
        opm_p90 = float(opm_hist_a.quantile(0.85)) if len(opm_hist_a) >= 3 else opm_ttm_val * 1.12
        # Post-expansion / sustained OPM lift
        opm_base = 0.55 * opm_ttm_val + 0.45 * opm_med if np.isfinite(opm_med) else opm_ttm_val
        if (clean_pivot or bool(_ov(ov, "verified_pivot", False)) or ("m_base" in ov) or ("opm_base" in ov)) and np.isfinite(opm_ttm_val) and opm_ttm_val > 0:
            opm_base = float(_ov(ov, "opm_base", opm_ttm_val))
            if clean_pivot:
                note(f"clean {pivot_stage.replace('_', ' ')} (OPM breakout + iROIC > ROIC): base terminal OPM held at TTM")
            elif bool(_ov(ov, "verified_pivot", False)) or ("m_base" in ov) or ("opm_base" in ov):
                note(f"verified pivot override: base terminal OPM held at {opm_base * 100:.1f}%")
        if cap_cycle_state == "CAPITAL_GLUT" and np.isfinite(opm_med):
            opm_base = min(opm_base, 0.92 * opm_med)
        if np.isfinite(q_d_opm) and q_d_opm <= -1.5:
            opm_base = min(opm_base, opm_ttm_val - 0.01)
        opm_bear = max(min(opm_p10, opm_base * 0.88), 0.04)
        opm_bear = min(opm_bear, opm_base)
        opm_bull = max(opm_p90, opm_base * 1.08)
        # CWIP + newly commissioned Gross Block operating-leverage bridge (RELIANCE, THELEELA, SANSERA, NRBBEARING)
        fa_lag = float(a_fa.iloc[-2]) if len(a_fa) >= 2 and a_fa.iloc[-2] > 0 else fa_last
        unprod_cap = max(cwip_last, 0.0) + 0.5 * max((fa_last - fa_lag) if (np.isfinite(fa_last) and np.isfinite(fa_lag)) else 0.0, 0.0)
        if np.isfinite(fa_lag) and fa_lag > 0 and unprod_cap > 0 and ebitda_ttm > 0:
            ebitda_yield = min(ebitda_ttm / fa_lag, 0.45)
            ebitda_bridge = ebitda_ttm + 0.65 * ebitda_yield * unprod_cap
            ebitda_bridge_ratio = float(np.clip(ebitda_bridge / ebitda_ttm, 1.0, 1.32))
            if ebitda_bridge_ratio > 1.04:
                note(f"CWIP/capex bridge: unproductive capital ({unprod_cap:.0f} Cr) lifts steady-state EBITDA capacity by +{(ebitda_bridge_ratio - 1)*100:.0f}%")
        m_term = {
            "bear": max(_opm_to_clean_nm(opm_bear), 0.01),
            "base": max(_opm_to_clean_nm(opm_base), 0.02),
            "bull": max(_opm_to_clean_nm(opm_bull), 0.03),
        }
        for s, opm_t in (("bear", opm_bear), ("base", opm_base), ("bull", opm_bull)):
            eb_p, eps_p = [], []
            for h in H:
                sales_h = ttm_sales * (1 + g[s]) ** h
                opm_h = opm_ttm_val + (opm_t - opm_ttm_val) * h / 3.0
                # CWIP ramps into earnings across Years 1..3
                ramp = 1.0 + (ebitda_bridge_ratio - 1.0) * min(h / 2.5, 1.0) * (0.5 if s == "bear" else 1.0)
                eb_h = sales_h * opm_h * ramp * attr / shares
                eb_p.append(eb_h)
                eps_p.append(max(eb_h * (1.0 - min(dep_sales_ratio / max(opm_h, 0.05), 0.65)) * (1.0 - tax_eff), 0.1))
            ebitda_ps_path[s] = eb_p
            lever[s] = eps_p
        out["scenario_inputs"] = {"growth": g, "terminal_opm": {"bear": opm_bear, "base": opm_base, "bull": opm_bull},
                                  "terminal_margin": m_term, "margin_ttm": m_ttm, "worst_margin": worst,
                                  "ebitda_bridge_ratio": ebitda_bridge_ratio}
        path_note = "CAPEX EV/EBITDA: Bridged EBITDA/share (CWIP ramp + normalized OPM) x EV/EBITDA - Net Debt"
    else:
        if ident == "COMMODITY":
            # Track C: 5-7Y Mid-Cycle OPM (not raw net profit margin!)
            opm_long = (a_opm / 100.0).dropna().iloc[-7:]
            if len(opm_long) >= 3 and np.isfinite(opm_ttm_val):
                opm_mid = float(opm_long.median())
                mid = max(_opm_to_clean_nm(opm_mid), 0.02)
                m_term = {
                    "bear": max(_opm_to_clean_nm(float(opm_long.quantile(0.20))), 0.015),
                    "base": mid,
                    "bull": max(_opm_to_clean_nm(float(opm_long.quantile(0.80))), mid * 1.15),
                }
            else:
                mid = float(margins.median()) if len(margins) >= 3 else m_ttm
                m_term = {"bear": worst if np.isfinite(worst) and worst > 0 else 0.7 * mid,
                          "base": mid, "bull": float(margins.quantile(0.75)) if len(margins) >= 4 else 1.3 * mid}
            g = {k: float(np.clip(v, -0.08, 0.12)) for k, v in g.items()}
            out["cycle"] = dict(mid_margin=mid, ttm_margin=m_ttm,
                                mid_eps=ttm_sales * mid * attr / shares if ttm_sales else np.nan)
        else:
            # Track D: Compounder / Quality Operating Business (winsorized clean operating margins!)
            base_m = float(hist_m.median()) if len(hist_m) else m_ttm
            if len(hist_m) >= 4 and (hist_m <= 0).any() and (hist_m.iloc[-3:] > 0).all():
                base_m = float(hist_m.iloc[-3:].median())
                note("loss years in 5Y record: base margin normalized on last 3 post-stress years")
            if np.isfinite(m_ttm) and m_ttm > base_m and (len(q_marg) >= 4 and (q_marg.iloc[-4:] > base_m).all() or (np.isfinite(q_d_opm) and q_d_opm >= 1.0)):
                base_m = 0.50 * base_m + 0.50 * m_ttm
                note("structural margin expansion: base terminal margin lifted halfway to clean TTM")
            if clean_pivot and np.isfinite(m_ttm) and m_ttm > base_m and (not np.isfinite(q_d_opm) or q_d_opm > -1.5) and cap_cycle_state != "CAPITAL_GLUT":
                base_m = m_ttm
                note(f"clean {pivot_stage.replace('_', ' ')} (OPM breakout + iROIC > ROIC): base terminal margin held at clean TTM")
            # Symmetric margin-crack guard (catches DIXON margin compression)
            if np.isfinite(q_d_opm) and q_d_opm <= -1.5 and np.isfinite(m_ttm) and m_ttm < base_m:
                base_m = 0.50 * base_m + 0.50 * m_ttm
                note(f"margin crack guard: 2Q OPM fell {q_d_opm:+.1f}pp YoY -- base margin pulled halfway to TTM")
            if cap_cycle_state == "CAPITAL_GLUT" and np.isfinite(base_m):
                base_m = min(base_m, float(hist_m.median()) * 0.92) if len(hist_m) else base_m * 0.92
                note("sector capital glut: terminal margin capped at 0.92x historical median")
            # Winsorized P15/P85 instead of raw min/max -> kills one-off spikes!
            m_bear_c = float(hist_m.quantile(0.15)) if len(hist_m) >= 3 else (base_m * 0.80)
            m_bull_c = float(hist_m.quantile(0.85)) if len(hist_m) >= 3 else (base_m * 1.15)
            if np.isfinite(m_ttm):
                m_bull_c = min(max(m_bull_c, m_ttm * 1.05), base_m * 1.35)
                m_bear_c = max(min(m_bear_c, m_ttm * 0.92), base_m * 0.55)
            m_term = {"bear": m_bear_c, "base": base_m, "bull": m_bull_c}
        if not np.isfinite(m_term["base"]) or m_term["base"] <= 0:
            m_term["base"] = max(0.5 * m_ttm if (np.isfinite(m_ttm) and m_ttm > 0) else 0.01, 0.01)
            out["f2_deviation"] = True
        if not np.isfinite(m_term["bear"]) or m_term["bear"] <= 0:
            m_term["bear"] = max(0.35 * m_term["base"], 0.01)
            out["f2_deviation"] = True
        for s in m_term:
            m_term[s] = _ov(ov, f"m_{s}", m_term[s])
        m_term["bear"] = min(m_term["bear"], m_term["base"] * 0.96)
        m_term["bull"] = max(m_term["bull"], m_term["base"] * 1.04)
        for s in ("bear", "base", "bull"):
            path = []
            for h in H:
                sales_h = ttm_sales * (1 + g[s]) ** h
                mh = m_term[s] if ident == "COMMODITY" else m_ttm + (m_term[s] - m_ttm) * h / 3
                path.append(sales_h * mh * attr / shares)
            lever[s] = path
        out["scenario_inputs"] = {"growth": g, "terminal_margin": m_term, "margin_ttm": m_ttm, "worst_margin": worst}
        path_note = ("Clean Operating EPS_h = TTM sales x (1+g)^h x clean_margin_h / shares" if ident != "COMMODITY" else
                     "COMMODITY: Mid-cycle OPM normalized EPS from Y1")

    if not all(np.isfinite(lever["base"])):
        return {**out, "status": "NO DATA", "reason": "base earnings path not computable (missing sales or margins)"}
    if not (all(np.isfinite(lever["bear"])) and all(np.isfinite(lever["bull"]))):
        lever["bear"] = [0.75 * b for b in lever["base"]]
        lever["bull"] = [1.25 * b for b in lever["base"]]
        out["data_fallback"] = True
    lever = _order(lever)
    out["lever"] = {s: [float(x) for x in v] for s, v in lever.items()}
    out["path_note"] = path_note
    lev0 = (clean_eps if (ident != "BFSI" and np.isfinite(clean_eps) and clean_eps > 0) else ttm_eps) if ident != "BFSI" else bvps
    ratio = lever["base"][0] / lev0 if lev0 else np.nan
    base_all_pos = all(np.isfinite(x) and x > 0 for x in lever["base"])
    out["sanity_1f"] = dict(ratio=ratio, ok=bool(base_all_pos and 0 < ratio < 2.5 and lev0 > 0) if np.isfinite(ratio) else False,
                            flag=bool(1.5 <= ratio < 2.5) if np.isfinite(ratio) else False)

    # ---- Damodaran Hurdle Rate (CAPM Ke / WACC + Bear-Clamp Macro Risk Premium) ----
    r = roic_info["ke"]
    if v3_info.get("mkt_regime") == "CHRONIC_BEAR_CLAMP":
        r = min(r + 0.015, 0.165)
        note("chronic bear regime: +150bps macro risk premium added to hurdle rate")
    r = _ov(ov, "hurdle", r)

    # ---- Phase 2C Cycle-Aware & Native-Track Multiple Model ----
    # Historical/fundamental anchor weight (no pro-cyclical HARD_EXIT slashing of own history!)
    w_own = 0.50
    own_med_eff = own_med
    if np.isfinite(out.get("peer_fit", np.nan)) and out["peer_fit"] > PEER_FIT_WEAK and np.isfinite(own_med_eff):
        w_own = 0.70

    # Compute Native Anchor Multiple per Track
    if ident == "BFSI":
        # Track A: Damodaran Terminal Justified P/B (65%) + Peer P/B (35%) — zero double-discounting & zero bubble own_p10 hack!
        is_tier1 = (mcap >= 1e12 and len(roe_hist_clean) >= 5 and float(roe_hist_clean.median()) >= r)
        alpha_bfsi = 0.75 if is_tier1 else 0.52
        just_pb = _cc.bfsi_terminal_pb(roe["base"], r, alpha=alpha_bfsi, us=us)
        just_pb_bear = _cc.bfsi_terminal_pb(roe["bear"], r + 0.008, alpha=alpha_bfsi * 0.85, us=us)
        just_pb_bull = _cc.bfsi_terminal_pb(roe["bull"], max(r - 0.006, 0.095), alpha=min(alpha_bfsi + 0.10, 0.85), us=us)
        if np.isfinite(just_pb) and np.isfinite(peer_med):
            neutral = 0.65 * just_pb + 0.35 * peer_med
        elif np.isfinite(just_pb):
            neutral = just_pb
        else:
            neutral = peer_med if np.isfinite(peer_med) else own_med_eff
        if not np.isfinite(neutral):
            return {**out, "status": "NO DATA", "reason": "no justified P/B or peer multiple"}
        note(f"BFSI Excess-Return Exit P/B = {just_pb:.2f}x (ROE {roe['base']:.1%} vs Ke {r:.1%}; peer {peer_med:.2f}x)")
    elif ev_ebitda_mode:
        # Track B: Sub-industry Peer EV/EBITDA (65%) + Damodaran Justified FCFF EV/EBITDA (35%)
        peer_ev_vals = _peer_col(ctx, pool.index, "ev_ebitda")
        peer_ev_vals = peer_ev_vals[(peer_ev_vals > 2.0) & (peer_ev_vals < 60.0)]
        sub_idx = ctx.funda.index[(ctx.funda.sector_granular == gran) & (ctx.funda.index != t)] if gran else []
        sub_ev_vals = _peer_col(ctx, sub_idx, "ev_ebitda")
        sub_ev_vals = sub_ev_vals[(sub_ev_vals > 2.0) & (sub_ev_vals < 60.0)]
        peer_ev_med = (float(sub_ev_vals.median()) if len(sub_ev_vals) >= 3
                       else (float(peer_ev_vals.median()) if len(peer_ev_vals) >= 3 else np.nan))
        dep_eb_rat = float(dep_last / ebitda_ttm) if (np.isfinite(ebitda_ttm) and ebitda_ttm > 0) else 0.22
        just_ev = _cc.justified_ev_ebitda(wacc=roic_info["wacc"], g_base=g["base"], roic_op=roic_op,
                                          tax_eff=tax_eff, dep_ebitda_ratio=dep_eb_rat, us=us)
        if np.isfinite(just_ev) and np.isfinite(peer_ev_med):
            neutral = 0.35 * just_ev + 0.65 * peer_ev_med
        elif np.isfinite(peer_ev_med):
            neutral = peer_ev_med
        elif np.isfinite(just_ev):
            neutral = just_ev
        else:
            neutral = 14.0
        note(f"EV/EBITDA track: peers {peer_ev_med:.1f}x + Justified FCFF {just_ev:.1f}x" if np.isfinite(peer_ev_med) else f"EV/EBITDA track: Justified FCFF {just_ev:.1f}x")
    else:
        anchors = [(v, w_) for v, w_ in ((own_med_eff, w_own), (peer_med, 1 - w_own)) if np.isfinite(v)]
        if not anchors:
            return {**out, "status": "NO DATA", "reason": "no own multiple history and no peers"}
        neutral = sum(v * w_ for v, w_ in anchors) / sum(w_ for _, w_ in anchors)
        # Blend 25% Damodaran fundamental P/E (INR g_inf=8%) so bubble-era histories stay anchored to ROIC economics
        if np.isfinite(roic_op) and roic_op > 0.05:
            just_pe = _cc._pv_pe_for_growth(g["base"], r, roic_op, us=us)
            if np.isfinite(just_pe) and 6.0 <= just_pe <= 90.0:
                neutral = 0.75 * neutral + 0.25 * just_pe

    diverge = (abs(own_med - peer_med) / min(own_med, peer_med)
               if np.isfinite(own_med) and np.isfinite(peer_med) else 0.0)
    mods = {}
    if "Promoter trend (4Q)" in sc:
        mods["promoter trend"] = 0.03 * sc["Promoter trend (4Q)"][0]
    if "FII+DII trend (4Q)" in sc:
        mods["FII/DII"] = 0.03 * sc["FII+DII trend (4Q)"][0]
    if len(a_np) >= 5:
        ups = int((a_np.diff().dropna().iloc[-4:] > 0).sum())
        mods["earnings predictability"] = 0.03 if ups == 4 else -0.03 if ups <= 1 else 0.0
    # Fundamental Capital-Cycle Regime Multiple Factor (chart-stage HARD_EXIT/SOFT_TRIM/CLEAN_STAGE2 cuts removed)
    cyc_mod = 0.0
    if cap_cycle_state == "CAPITAL_GLUT" or capex_info["inv_trap"]:
        cyc_mod -= 0.07
    elif cap_cycle_state == "CAPITAL_SCARCITY":
        cyc_mod += 0.04
    mods["cycle & capital regime"] = cyc_mod
    for k in ("management", "governance", "news flow", "analyst revisions", "policy/macro"):
        mods[k] = 0.0
    mods_sum = float(np.clip(sum(mods.values()) + _ov(ov, "modifier_pct", 0.0) / 100, -0.35, 0.25))
    base_m_ = neutral * (1 + mods_sum)

    # Sector ceiling (recorded with historical_anchor for reference)
    if ev_ebitda_mode:
        ceiling = max(base_m_ * 1.15, 38.0)
    else:
        ceiling = 1.35 * sector_med if np.isfinite(sector_med) else np.inf
        if ident != "BFSI" and np.isfinite(roce_eff) and roce_eff >= 0.22 and g["base"] >= 0.15:
            ceiling = max(ceiling, 1.65 * sector_med)
        if ident == "BFSI" and np.isfinite(sector_med) and roe.get("base", 0) >= 0.15:
            ceiling = max(ceiling, 1.65 * sector_med)
    capped = base_m_ > ceiling
    base_m_ = min(base_m_, ceiling)
    historical_base_mult = float(base_m_)

    # Spot multiple for current track (locked OOS anchor from exitpe formula.py)
    spot_mult = (spot_pb if ident == "BFSI"
                 else (roic_info["ev_ebitda"] if ev_ebitda_mode else spot_pe_clean))

    # Weights chosen before band sizing so sd_h matches weighted horizon
    wkey = str(ov.get("weights", "")).upper()
    if wkey not in WEIGHTS:
        wkey = "BACK" if (ident == "COMMODITY" and np.isfinite(m_ttm) and m_ttm > out.get("cycle", {}).get("mid_margin", np.inf)) else "BALANCED"
    w = WEIGHTS[wkey]
    h_w = float(sum(w[j] * H[j] for j in range(len(H))))

    # ---- Reverse-Implied Expectations (Mauboussin / Damodaran) ----
    if ident == "BFSI":
        implied_metric = _cc.solve_implied_roe_bfsi(spot_pb, r, payout=pay, alpha=alpha_bfsi, us=us)
        delivered_metric = roe["base"]
        exp_gap_pp = (delivered_metric - implied_metric) * 100.0 if (np.isfinite(delivered_metric) and np.isfinite(implied_metric)) else np.nan
        exp_label = "ROE"
        implied_cap_years = np.nan
    else:
        implied_metric = _cc.solve_implied_growth_5y(spot_pe_clean, r, roic_op, us=us)
        deliv_parts = [x for x in (ttm_yoy, _cagr(a_np, 3), q2_sales_yoy) if np.isfinite(x)]
        delivered_metric = float(np.clip(np.median(deliv_parts), -0.10, 0.55)) if deliv_parts else base_g
        exp_gap_pp = (delivered_metric - implied_metric) * 100.0 if (np.isfinite(delivered_metric) and np.isfinite(implied_metric)) else np.nan
        exp_label = "5Y EPS CAGR"
        implied_cap_years = _cc.solve_implied_cap_years(spot_pe_clean, r, g["base"], roic_op, us=us)

    # Cyclical peak-margin informational watch badge (NEVER double-cuts exit P/E since COMMODITY EPS is already mid-cycle normalized!)
    cyclical_peak_guard = False
    if ident == "COMMODITY" and len(a_opm.dropna()) >= 3 and np.isfinite(opm_ttm_val):
        opm_7y_med = float((a_opm / 100.0).dropna().iloc[-7:].median())
        if opm_7y_med > 0 and opm_ttm_val > 1.25 * opm_7y_med:
            cyclical_peak_guard = True
            note(f"cyclical peak-margin watch: TTM OPM {opm_ttm_val:.1%} > 1.25x 7Y median {opm_7y_med:.1%} -- "
                 f"earnings normalized to mid-cycle OPM (no artificial exit-multiple cap)")
    cyclical_low_pe_mirage = bool(
        cyclical_peak_guard and ident == "COMMODITY" and not ev_ebitda_mode
        and np.isfinite(spot_mult) and spot_mult < 18.0
    )

    # Base multiple: locked OOS `rich` half give-back from formula.py: m0 * (E0 / E_base)^0.5
    # (beat keep_spot at every locked horizon 0.5Y/1Y/2Y/3Y & beat flat price at 3Y with near-zero bias!)
    if ev_ebitda_mode:
        e0_basis = float(ebitda_ttm / shares) if (np.isfinite(ebitda_ttm) and shares > 0) else np.nan
        e_base_w = float(sum(w[j] * ebitda_ps_path["base"][j] for j in range(len(H))))
    else:
        e0_basis = float(lev0) if np.isfinite(lev0) else np.nan
        e_base_w = float(sum(w[j] * lever["base"][j] for j in range(len(H))))

    giveback_mult = 1.0
    near_zero_eps_guard = False
    if np.isfinite(spot_mult) and spot_mult > 0:
        if np.isfinite(e0_basis) and e0_basis > 0 and np.isfinite(e_base_w) and e_base_w > 0:
            raw_eb_ratio = float(e0_basis / e_base_w)
            if raw_eb_ratio < 0.40:
                # Near-zero / trough-distorted TTM EPS: cancel depressed e0 denominator cleanly
                # so E_base * M_base stays anchored near CMP (~1.25x undiscounted -> ~1.0x PV)
                # instead of exploding to 10x-23x CMP (e.g. ETERNAL, TARSONS, GRAPHITE).
                near_zero_eps_guard = True
                giveback_mult = float(1.25 * raw_eb_ratio)
                mult_base_v6 = float(spot_mult * giveback_mult)
                note(f"near-zero TTM earnings guard (forecast {e_base_w / e0_basis:.1f}x spot): "
                     f"exit multiple normalized to {mult_base_v6:.1f}x on forecast earnings base")
            else:
                gb_ratio = float(np.clip(raw_eb_ratio, 0.40, 2.50))
                giveback_mult = float(gb_ratio ** 0.5)
                mult_base_v6 = float(spot_mult * giveback_mult)
                if abs(giveback_mult - 1.0) >= 0.03:
                    note(f"OOS half give-back multiple: spot {spot_mult:.1f}x -> base {mult_base_v6:.1f}x "
                         f"({(giveback_mult - 1.0) * 100:+.0f}% on forecast earnings change)")
        else:
            mult_base_v6 = float(spot_mult)
    else:
        mult_base_v6 = float(base_m_)

    # Bounded Y2-Y3 ImpG expectation tilt (Non-BFSI, 5-fold Group-CV PBO <= 0.20, lifts 2Y/3Y Rank IC to +0.05)
    impg_tilt_23 = 1.0
    if ident != "BFSI" and (not near_zero_eps_guard) and np.isfinite(implied_metric):
        _raw_tilt = float(np.exp(np.clip(-0.35 * (implied_metric - 0.25), -0.20, 0.20)))
        if cyclical_peak_guard:
            _raw_tilt = min(_raw_tilt, 1.0)
        impg_tilt_23 = _raw_tilt
        if abs(impg_tilt_23 - 1.0) >= 0.03:
            note(f"Y2-Y3 ImpG expectation tilt ({implied_metric:.1%} bar): exit multiple {(impg_tilt_23 - 1.0) * 100:+.0f}% on Y2-Y3")

    # Cap-scaled 80% log-spread band (from locked OOS study formula.py: SD_RICH * CAP_F)
    if us:
        cap_tier, cap_f = (("Large", 0.75) if mcap >= 5e10 else ("Mid", 0.92) if mcap >= 1e10 else ("Small", 1.21))
    else:
        cap_tier, cap_f = (("Large", 0.75) if mcap >= 1e12 else ("Mid", 0.92) if mcap >= 2.5e11 else ("Small", 1.21))
    sd_h = float(np.interp(h_w, (0.5, 1.0, 2.0, 3.0), (0.32, 0.50, 0.75, 0.75))) * cap_f
    half_log = 0.55 * 1.2816 * sd_h
    bear_m = float(np.clip(mult_base_v6 * np.exp(-half_log), 0.25 * mult_base_v6, 0.90 * mult_base_v6))
    bull_m = float(np.clip(mult_base_v6 * np.exp(+half_log), 1.10 * mult_base_v6, 2.75 * mult_base_v6))

    # Durable Re-Rating Test retained strictly as informational badge
    peer_g = ctx.peer_cagr3.get(t)
    peers_g = [ctx.peer_cagr3[x] for x in pool.index if x in ctx.peer_cagr3]
    share_gain = (peer_g is not None and len(peers_g) >= 3 and peer_g > float(np.median(peers_g)))
    pit_growth_ok = (not np.isfinite(q2_sales_yoy) or q2_sales_yoy >= 0.12) and (not np.isfinite(q_pat_yoy) or q_pat_yoy >= 0.15)
    smart_money_ok = (not np.isfinite(fii_dii_chg_2q) or fii_dii_chg_2q >= -0.50) and (not np.isfinite(holders_chg_1q) or holders_chg_1q < 0.15)
    no_glut_shield = (cap_cycle_state != "CAPITAL_GLUT") and (not v3_crash_shield) and (not capex_info["inv_trap"])
    if ident == "BFSI":
        rerate = bool(share_gain and pit_growth_ok and smart_money_ok and no_glut_shield
                      and roe["base"] >= 0.15 and (not np.isfinite(nn_cur) or nn_cur <= 1.25))
    else:
        rerate = bool(share_gain and pit_growth_ok and smart_money_ok and no_glut_shield
                      and np.isfinite(roce_eff) and roce_eff >= 0.18
                      and (not np.isfinite(cfo_pat) or cfo_pat >= 0.75 or capex_info["cwip_inflect"]))
    rerate = bool(_ov(ov, "rerating_pass", float(rerate)))

    precedence, indeterminate = False, False
    out["ceiling_applies"] = bool(cyclical_peak_guard)
    mult = {"bear": _ov(ov, "mult_bear", bear_m), "base": _ov(ov, "mult_base", mult_base_v6),
            "bull": _ov(ov, "mult_bull", bull_m)}

    mult_kind = "P/B" if ident == "BFSI" else ("EV/EBITDA" if ev_ebitda_mode else "PE")
    out["multiple"] = dict(kind=mult_kind, own_5y_median=own_med, own_5y_p10=own_p10,
                           own_5y_min=own_min, own_months=int(len(own)), peer_median=peer_med,
                           peers=int(len(peer_vals)), peer_names=out.get("peers", []), sector_median=sector_med, neutral=neutral,
                           historical_anchor=historical_base_mult, sd_h=round(sd_h, 3), cap_tier=cap_tier,
                           cyclical_peak_guard=cyclical_peak_guard, giveback_mult=round(giveback_mult, 3),
                           near_zero_eps_guard=near_zero_eps_guard,
                           impg_tilt_23=round(impg_tilt_23, 3),
                           cyclical_low_pe_mirage=cyclical_low_pe_mirage,
                           modifiers=mods, modifiers_sum=mods_sum, ceiling=ceiling, capped=capped,
                           spot=spot_mult, rerating_test=rerate, share_gain=share_gain,
                           precedence=precedence, indeterminate=indeterminate, anchor_divergence=diverge, **mult)

    # ---- Scenario Fair Values (with Interim Dividends + Excess Cash Credit!) ----
    rho = 0.25 if ident in ("BFSI", "COMMODITY") else (0.50 if (np.isfinite(fcf_pat) and fcf_pat >= 0.5 and np.isfinite(roce_eff) and roce_eff >= 0.20) else 0.35)
    rho = _ov(ov, "rho", rho)
    out.update(rho=rho, hurdle=r, weights=wkey)

    pay_rate = float(np.clip((a_pay.dropna().iloc[-3:].median() / 100.0) if len(a_pay.dropna()) else 0.15, 0.0, 0.80))
    dy = float(np.clip(pay_rate * ttm_eps / price, 0.0, 0.10)) if (price > 0 and ttm_eps > 0) else 0.0
    # Interim dividends PV over weighted 1-3Y horizon.
    # NOTE: Do NOT add excess_cash_ps on top of full-price P/E (spot_pe_clean = price / clean_eps already
    # embeds liquid investments in `price`; adding excess_cash_ps again double-counted cash on ~72 stocks).
    excess_cash_ps = 0.0
    if ident != "BFSI" and not ev_ebitda_mode and inv_last > 0.15 * (mcap / 1e7) and borr_last < 0.2 * inv_last:
        _net_inv_ps = float((0.85 * inv_last - borr_last) / shares) if shares > 0 else 0.0
        note(f"cash-rich balance sheet: liquid investments {'$' if us else 'Rs'}{_net_inv_ps:,.0f}/sh (already reflected in CMP / P/E; not double-counted)")

    net_debt_ps = float(roic_info["net_debt_cr"] / shares) if shares > 0 else 0.0
    # Horizon-aware multiple scaling: 1Y stronger give-back (gamma=0.75, PBO=0.00) + Y2-Y3 bounded ImpG tilt
    h_mult_scale = []
    for j, h in enumerate(H):
        if near_zero_eps_guard or not (np.isfinite(spot_mult) and spot_mult > 0 and np.isfinite(e0_basis) and e0_basis > 0 and mult_base_v6 > 0):
            h_mult_scale.append(1.0)
        else:
            e_bh = float(ebitda_ps_path["base"][j] if ev_ebitda_mode else lever["base"][j])
            _gamma_h = 0.75 if h == 1 else 0.50
            _gb_h = float(np.clip(e0_basis / e_bh, 0.40, 2.50) ** _gamma_h) if (np.isfinite(e_bh) and e_bh > 0) else giveback_mult
            _tilt_h = 1.0 if h == 1 else impg_tilt_23
            h_mult_scale.append(float(np.clip((spot_mult * _gb_h * _tilt_h) / max(mult_base_v6, 1e-6), 0.65, 1.35)))
    if len(h_mult_scale) >= 1 and abs(h_mult_scale[0] - 1.0) >= 0.03:
        note(f"1Y give-back (gamma=0.75) dampens 1Y EPS-surprise multiple noise ({(h_mult_scale[0] - 1.0) * 100:+.0f}% vs blended multiple)")

    bl = {}
    y3 = {}
    for s in ("bear", "base", "bull"):
        pv_s = 0.0
        for j, h in enumerate(H):
            # Interim dividend PV through year h
            div_pv = sum((price * dy * ((1 + max(g.get(s, 0.05), 0.0)) ** (k - 1))) / ((1 + r) ** k) for k in range(1, int(h) + 1))
            mult_sh = mult[s] * h_mult_scale[j]
            if ev_ebitda_mode:
                eq_val_h = max(ebitda_ps_path[s][j] * mult_sh - net_debt_ps, 0.50 * bvps if np.isfinite(bvps) and bvps > 0 else 1.0)
                pv_s += w[j] * (eq_val_h / ((1 + r) ** h) + div_pv)
            else:
                pv_s += w[j] * (lever[s][j] * mult_sh / ((1 + r) ** h) + div_pv)
        bl[s] = float(max(pv_s + excess_cash_ps, 1.0))
        mult_s3 = mult[s] * h_mult_scale[2]
        if ev_ebitda_mode:
            y3[s] = float(max(ebitda_ps_path[s][2] * mult_s3 - net_debt_ps, 1.0))
        else:
            y3[s] = float(max(lever[s][2] * mult_s3 + excess_cash_ps, 1.0))

    # Fundamental Uncertainty Multiplier (driven by business predictability, NEVER trailing 52w price noise!)
    opm_cv = float(opm_hist_a.std() / max(abs(opm_hist_a.mean()), 0.02)) if len(opm_hist_a) >= 3 else 0.25
    u_mult = 1.0
    if opm_cv > 0.22:
        u_mult += 0.15
    if ident != "BFSI" and np.isfinite(cfo_pat) and cfo_pat < 0.70:
        u_mult += 0.15
    if years < 5 or len(q_np) < 8:
        u_mult += 0.18
    if ident != "BFSI" and np.isfinite(de) and de > 1.0:
        u_mult += 0.10
    uncertainty = "TIGHT" if u_mult <= 1.05 else ("MODERATE" if u_mult <= 1.25 else "WIDE")
    out["uncertainty"] = uncertainty
    out["u_mult"] = round(u_mult, 2)
    out["e_widened"] = 1.0

    # ---- Phase 2D Calibrated Log-Normal Simulation ----
    V, reg, am = simulate_lognormal(bl["bear"], bl["base"], bl["bull"], probs, u_mult=u_mult, n=n, seed=SEED)
    pct = float((V < price).mean() * 100)
    qs = np.percentile(V, [5, 10, 20, 25, 40, 50, 70, 75, 88, 90, 95])
    Q = dict(zip(["P5", "P10", "P20", "P25", "P40", "P50", "P70", "P75", "P88", "P90", "P95"], map(float, qs)))
    out["dist"] = dict(Q, mean=float(V.mean()), sd=float(V.std()), cmp_pct=pct, n=n, seed=SEED)
    if Q["P10"] <= 0 or Q["P50"] <= 0:
        return {**out, "status": "OUT OF SCOPE", "reason": f"loss-making earnings path: P50 {Q['P50']:,.0f}"}
    out["grid"] = [float(x) for x in np.percentile(V, np.arange(1, 100))]
    out["blends"] = bl
    out["regimes"] = {s: dict(share=float((reg == k).mean()), mean=float(V[reg == k].mean()) if (reg == k).any() else np.nan)
                      for k, s in enumerate(("bear", "base", "bull"))}
    out["cagr"] = {s: float((y3[s] / price) ** (1 / 3) - 1 + dy) if y3[s] > 0 else np.nan for s in y3}
    out["div_yield"] = dy

    out["expectations"] = dict(
        metric_kind=exp_label,
        implied=float(implied_metric) if np.isfinite(implied_metric) else np.nan,
        delivered=float(delivered_metric) if np.isfinite(delivered_metric) else np.nan,
        gap_pp=round(float(exp_gap_pp), 1) if np.isfinite(exp_gap_pp) else np.nan,
        implied_cap_years=round(float(implied_cap_years), 1) if np.isfinite(implied_cap_years) else np.nan,
    )
    top250_ranking_caveat = bool(cap_tier in ("Large", "Mid"))
    weak_smallcap_avoid = bool(
        ident != "BFSI"
        and cap_tier == "Small"
        and np.isfinite(implied_metric) and implied_metric > 0.38
        and (
            pivot_cash_flag == "RED_TRAP"
            or (earnings_quality_cliff and (not np.isfinite(roic_op) or roic_op < 0.15))
        )
    )
    trough_conviction_score = 0
    high_conviction_trough = False
    if ident != "BFSI":
        # Use split-invariant annual PAT (not split-unadjusted Screener EPS) so splits/bonuses never fake a trough.
        _a_np_t = a_np.dropna()
        _np_1y_chg = (
            float(_a_np_t.iloc[-1] / _a_np_t.iloc[-2] - 1.0)
            if (len(_a_np_t) >= 2 and float(_a_np_t.iloc[-2]) > 0) else np.nan
        )
        if np.isfinite(_np_1y_chg) and _np_1y_chg < -0.20:
            _fa_cw = a_fa_fy.add(a_cwip_fy.reindex(a_fa_fy.index).fillna(0.0), fill_value=np.nan).dropna()
            _fc_1y = float(_fa_cw.iloc[-1] / _fa_cw.iloc[-2] - 1.0) if (len(_fa_cw) >= 2 and float(_fa_cw.iloc[-2]) > 0) else np.nan
            _sal_a = a_sales.dropna()
            _sal_1y = float(_sal_a.iloc[-1] / _sal_a.iloc[-2] - 1.0) if (len(_sal_a) >= 2 and float(_sal_a.iloc[-2]) > 0) else np.nan
            _cfo_0 = float(a_cfo.iloc[-1]) if len(a_cfo) else np.nan
            _pay_0 = float(a_pay.iloc[-1]) if len(a_pay) else np.nan
            _opm_a = a_opm.dropna() / 100.0
            _opm_vs_m = (
                float(_opm_a.iloc[-1] - _opm_a.iloc[:-1].iloc[-5:].median())
                if len(_opm_a) >= 3 else np.nan
            )
            trough_conviction_score = (
                int(np.isfinite(_fc_1y) and _fc_1y >= 0.12)
                + int(np.isfinite(_sal_1y) and _sal_1y >= 0.0)
                + int(np.isfinite(_cfo_0) and _cfo_0 > 0 and (not np.isfinite(de) or de < 0.80))
                + int(np.isfinite(_pay_0) and _pay_0 > 0)
                + int((np.isfinite(_opm_vs_m) and _opm_vs_m <= -0.015) or (np.isfinite(implied_metric) and implied_metric < 0.18))
            )
            high_conviction_trough = bool(trough_conviction_score >= 4)

    if isinstance(out.get("snapshot"), dict):
        out["snapshot"]["iroic_3y"] = float(iroic_3y) if np.isfinite(iroic_3y) else np.nan
        out["snapshot"]["earnings_quality_cliff"] = earnings_quality_cliff
        out["snapshot"]["accrual_ratio"] = round(accrual_ratio, 4) if np.isfinite(accrual_ratio) else np.nan
        out["snapshot"]["pivot_stage"] = pivot_stage
        out["snapshot"]["clean_pivot"] = clean_pivot
        out["snapshot"]["pivot_cash_flag"] = pivot_cash_flag
        out["snapshot"]["top250_ranking_caveat"] = top250_ranking_caveat
        out["snapshot"]["weak_smallcap_avoid"] = weak_smallcap_avoid
        out["snapshot"]["confirmed_2q_pat_fall"] = confirmed_2q_pat_fall
        out["snapshot"]["cyclical_low_pe_mirage"] = cyclical_low_pe_mirage
        out["snapshot"]["trough_conviction_score"] = trough_conviction_score
        out["snapshot"]["high_conviction_trough"] = high_conviction_trough
        out["snapshot"]["impg_tilt_23"] = round(impg_tilt_23, 3)
    out["earnings_quality_cliff"] = earnings_quality_cliff
    out["accrual_ratio"] = round(accrual_ratio, 4) if np.isfinite(accrual_ratio) else np.nan
    out["pivot_stage"] = pivot_stage
    out["clean_pivot"] = clean_pivot
    out["pivot_cash_flag"] = pivot_cash_flag
    out["top250_ranking_caveat"] = top250_ranking_caveat
    out["weak_smallcap_avoid"] = weak_smallcap_avoid
    out["confirmed_2q_pat_fall"] = confirmed_2q_pat_fall
    out["cyclical_low_pe_mirage"] = cyclical_low_pe_mirage
    out["trough_conviction_score"] = trough_conviction_score
    out["high_conviction_trough"] = high_conviction_trough
    out["impg_tilt_23"] = round(impg_tilt_23, 3)
    out["valuation_mode"] = "RICH_HORIZON_GIVEBACK_V62"
    if ev_ebitda_mode:
        out["business_path"] = dict(
            metric="EBITDA/sh",
            ttm=float(ebitda_ttm / shares) if (np.isfinite(ebitda_ttm) and shares > 0) else np.nan,
            bear=[float(x) for x in ebitda_ps_path["bear"]],
            base=[float(x) for x in ebitda_ps_path["base"]],
            bull=[float(x) for x in ebitda_ps_path["bull"]],
            net_debt_ps=round(net_debt_ps, 2),
            eps_ttm=float(lev0) if np.isfinite(lev0) else np.nan,
        )
    else:
        out["business_path"] = dict(
            metric="BVPS" if ident == "BFSI" else "EPS",
            ttm=float(lev0) if np.isfinite(lev0) else np.nan,
            bear=[float(x) for x in lever["bear"]],
            base=[float(x) for x in lever["base"]],
            bull=[float(x) for x in lever["bull"]],
        )

    # Zero-rerating Counterfactual Value (base path at today's spot multiple)
    if np.isfinite(spot_mult) and spot_mult > 0:
        if ev_ebitda_mode:
            cf = float(sum(w[j] * max(ebitda_ps_path["base"][j] * spot_mult - net_debt_ps, 1.0) / ((1 + r) ** h) for j, h in enumerate(H)) + excess_cash_ps)
            cf_y3 = float(max(ebitda_ps_path["base"][2] * spot_mult - net_debt_ps, 1.0))
        else:
            cf = float(sum(w[j] * lever["base"][j] * spot_mult / ((1 + r) ** h) for j, h in enumerate(H)) + excess_cash_ps)
            cf_y3 = float(max(lever["base"][2] * spot_mult + excess_cash_ps, 1.0))
        cf_cagr_3y = float((cf_y3 / price) ** (1 / 3) - 1 + dy) if (price > 0 and cf_y3 > 0) else np.nan
    else:
        cf = np.nan
        cf_cagr_3y = np.nan
    cf_upside_pct = ((cf / price) - 1.0) * 100.0 if (np.isfinite(cf) and price > 0) else np.nan

    # ---- Tier 3: Trap & Re-Rating Guardrails ----
    trap_flags: list[str] = []
    rerate_flags: list[str] = []
    early_turnaround = False
    _thr = v3_info.get("throttle_pct", np.nan)
    _systemic_washout = bool(np.isfinite(_thr) and float(_thr) <= 10.0)
    if v3_crash_shield and not _systemic_washout:
        if (
            np.isfinite(q2_sales_yoy) and q2_sales_yoy >= 0.15
            and np.isfinite(q_pat_yoy) and q_pat_yoy >= 0.25
            and np.isfinite(fii_dii_chg_2q) and fii_dii_chg_2q >= 1.0
            and (not np.isfinite(peer_med) or not np.isfinite(spot_mult) or spot_mult <= 1.05 * peer_med)
        ):
            early_turnaround = True
            rerate_flags.append("EARLY_TURNAROUND_EXEMPT")
        else:
            trap_flags.append("SECTOR_HARD_EXIT_SHIELD")
    elif v3_crash_shield and _systemic_washout:
        rerate_flags.append("SYSTEMIC_WASHOUT_WATCH")
    if np.isfinite(own_med) and np.isfinite(spot_mult) and spot_mult < 0.70 * own_med and np.isfinite(cf_upside_pct) and cf_upside_pct < 0:
        trap_flags.append("ERA_ANCHOR_MIRAGE")
    if cap_cycle_state == "CAPITAL_GLUT" or capex_info["inv_trap"]:
        trap_flags.append("CAPEX_GLUT_TRAP")
    if (np.isfinite(q_pat_yoy) and q_pat_yoy <= 0.0) or (np.isfinite(q_d_opm) and q_d_opm <= -2.0) or decel_sharp:
        trap_flags.append("EARNINGS_DECEL_CRACK")
    if np.isfinite(fii_dii_chg_2q) and fii_dii_chg_2q <= -1.0 and np.isfinite(holders_chg_1q) and holders_chg_1q >= 0.12:
        trap_flags.append("RETAIL_CROWD_EXIT")

    if qtr_ei:
        rerate_flags.append("PIT_INFLECTION")
    if capex_info["cwip_inflect"] and cap_cycle_state != "CAPITAL_GLUT":
        rerate_flags.append("CAPEX_CATALYST")
    if np.isfinite(fii_dii_chg_1q) and fii_dii_chg_1q >= 0.25:
        rerate_flags.append("SMART_MONEY_ADDING")
    out["trap_flags"] = trap_flags
    out["rerate_flags"] = rerate_flags
    out["early_turnaround"] = early_turnaround
    out["cf_upside_pct"] = round(float(cf_upside_pct), 1) if np.isfinite(cf_upside_pct) else np.nan
    out["cf_cagr_3y"] = float(cf_cagr_3y) if np.isfinite(cf_cagr_3y) else np.nan

    # ---- Gates (v5.0: C + 1F are hard sanity blocks; A/B/E are informational quality badges!) ----
    gates = {}
    disc = (bl["bull"] - bl["base"]) / bl["base"] if bl["base"] else np.nan
    a_ok = Q["P90"] >= 0.85 * bl["bull"] and Q["P10"] <= 1.15 * bl["bear"]
    gates["A"] = dict(ok=bool(a_ok), informative=bool(disc >= 0.12),
                      detail=f"P10 {Q['P10']:.0f} vs Bear {bl['bear']:.0f}; P90 {Q['P90']:.0f} vs Bull {bl['bull']:.0f}; spread {Q['P90']/max(Q['P10'],1):.2f}x")
    mass = float((V < bl["base"]).mean())
    target = pb + pbase / 2
    gates["B"] = dict(ok=bool(abs(mass - target) <= 0.15), detail=f"P(V<base) {mass:.0%} vs {target:.0%}")
    impl = V.mean() / am - 1 if am > 0 else 0.0
    se = float(V.std() / np.sqrt(n) / am) if am > 0 else 0.0
    gates["C"] = dict(ok=bool(abs(impl) <= max(0.02, 3.5 * se)),
                      detail=f"log-normal mean {V.mean():.0f} vs analytic {am:.0f} ({impl:+.2%})")
    trig = np.isfinite(spot_mult) and spot_mult > mult["bull"]
    near = np.isfinite(spot_mult) and not trig and spot_mult >= 0.9 * mult["bull"]
    cf_s = f"{cf:.0f}" if np.isfinite(cf) else "n/a"
    spot_s = f"{spot_mult:.1f}x" if np.isfinite(spot_mult) else "n/a"
    gates["D"] = dict(ok=True, triggered=bool(trig), near=bool(near), counterfactual=float(cf) if np.isfinite(cf) else np.nan,
                      detail=f"spot {spot_s} vs bull {mult['bull']:.1f}x; zero-rerate PV = {cf_s} ({cf_upside_pct:+.0f}% vs CMP)" if np.isfinite(cf_upside_pct) else f"spot {spot_s} vs bull {mult['bull']:.1f}x")
    disp = (Q["P90"] - Q["P10"]) / Q["P50"] if Q["P50"] > 0 else np.nan
    gates["E"] = dict(ok=True, detail=f"Fundamental uncertainty {uncertainty} (U={u_mult:.2f}, (P90-P10)/P50={disp:.2f})")
    f1_ok = not (("p_bear_pp" in ov) and not any(k in ov for k in ("g_bear", "m_bear", "roe_bear", "mult_bear")))
    gates["F"] = dict(ok=bool(f1_ok), detail=("F1 ok" if f1_ok else "FAIL: event prob without bear path") + f"; track={track}")
    out["gates"] = gates
    # Hard blockers are ONLY engine sanity (C), data jump sanity (1F), and override integrity (F1)
    gates_ok = bool(gates["C"]["ok"] and gates["F"]["ok"] and out["sanity_1f"]["ok"])
    out["gates_ok"] = gates_ok

    # ---- Verdict + Trap Guardrail Cap ----
    v = _verdict(pct, conf, gates_ok)
    if not gates_ok:
        failed = [k for k in ("C", "F") if not gates[k]["ok"]] + ([] if out["sanity_1f"]["ok"] else ["1F"])
        out["rating"] = f"UNRATED (gate {', '.join(failed)})"
        out["provisional"] = f"({v}) gate {', '.join(failed)}"
    elif early_turnaround and v in ("STRONG BUY", "BUY", "ACCUMULATE"):
        out["rating"] = "EARLY TURNAROUND · WAIT STAGE-2"
    elif trap_flags and v in ("STRONG BUY", "BUY", "ACCUMULATE"):
        # Hard Trap Guardrail: NEVER flash BUY/ACCUMULATE on a broken-sector / earnings-crack / crowd-exit trap!
        top_trap = trap_flags[0].replace("_", " ").title()
        out["rating"] = f"HOLD (Trap: {top_trap})"
    else:
        out["rating"] = v + (" · INDICATIVE" if ident == "COMMODITY" else "")
    out["verdict_raw"] = v
    out["ladder"] = dict(deep_add=Q["P20"], accumulate=Q["P40"], fair_lo=Q["P40"], fair_hi=Q["P70"], trim=Q["P88"])
    out["pivot"] = "ROE / credit path" if ident == "BFSI" else ("EBITDA & capex ramp" if ev_ebitda_mode else "margin & multiple")
    if ident == "COMMODITY":
        c_ = out["cycle"]
        out["cycle"]["statement"] = (f"TTM EPS {ttm_eps:.1f} is {ttm_eps / c_['mid_eps'] - 1:+.0%} vs mid-cycle "
                                     f"{c_['mid_eps']:.1f} (mid-cycle P/E {price / c_['mid_eps']:.1f}x)") if c_.get("mid_eps") else ""

    # ---- P4 knob sensitivity + percentile band (active v6.2 parameters only) ----
    if knobs:
        sens, kfac = {}, {}
        def pct_scale(fac: float, lab: str):
            V2 = V * fac
            kfac[lab] = float(fac)
            return float((V2 < price).mean() * 100)
        # Approximate 3Y discount-rate sensitivity: +/-1pp hurdle shifts PV by ~-/+2.2%
        sens["hurdle -1pp"] = pct_scale(((1 + r) / max(1 + r - 0.01, 1.01)) ** 2.2, "hurdle -1pp")
        sens["hurdle +1pp"] = pct_scale(((1 + r) / (1 + r + 0.01)) ** 2.2, "hurdle +1pp")
        # Active v6.2 give-back elasticity sensitivity (gamma +/-0.15 on forecast/spot earnings ratio)
        if (not near_zero_eps_guard) and np.isfinite(e0_basis) and e0_basis > 0 and np.isfinite(e_base_w) and e_base_w > 0:
            _gb_r = float(np.clip(e0_basis / e_base_w, 0.40, 2.50))
            if abs(_gb_r - 1.0) >= 0.05:
                sens["give-back -0.15"] = pct_scale(float(np.clip(_gb_r ** (-0.15), 0.75, 1.30)), "give-back -0.15")
                sens["give-back +0.15"] = pct_scale(float(np.clip(_gb_r ** (+0.15), 0.75, 1.30)), "give-back +0.15")
        cuts = [c for c, _ in LADDER[:-1]]
        band = lambda x: sum(x >= c for c in cuts)
        out["sensitivity"] = dict(sens)
        out["knob_dependent"] = any(band(x) != band(pct) for x in sens.values())
        extra = {}
        # Active v6.2 growth-path sensitivity (+/-2pp annual compounding over ~2.2Y weighted horizon)
        extra["base growth -2pp"] = pct_scale(float((1.0 - 0.02) ** 2.2), "base growth -2pp")
        extra["base growth +2pp"] = pct_scale(float((1.0 + 0.02) ** 2.2), "base growth +2pp")
        runs = {**sens, **extra}
        lo_lab = min(runs, key=runs.get) if runs else None
        hi_lab = max(runs, key=runs.get) if runs else None
        p_lo = min([pct] + list(runs.values()))
        p_hi = max([pct] + list(runs.values()))
        ks = [1.0] + list(kfac.values())
        out["band"] = dict(p_lo=float(p_lo), p_hi=float(p_hi), width=float(p_hi - p_lo),
                           k_lo=float(min(ks)), k_hi=float(max(ks)), runs={k_: float(v_) for k_, v_ in runs.items()},
                           widest=[lo_lab, hi_lab], bucket_lo=val_bucket(p_lo), bucket_hi=val_bucket(p_hi),
                           firmness="FIRM" if p_hi - p_lo <= 12 else "SOFT" if p_hi - p_lo <= 26 else "WIDE")
    out["quality"] = quality_profile(out, gates, Q, bl, mass, target, indeterminate, conf, ident)
    out["status"] = "OK"
    out["engine_line"] = f"{ENGINE}, track={track}, hurdle={r:.1%}, uncertainty={uncertainty}, N={n}"
    out["known_limits"] = KNOWN_LIMITS
    return out


QUALITY = {0: ("✅", "Clean"), 1: ("🟡", "Caution"), 2: ("🟠", "Weak"), 3: ("🔴", "Unreliable")}


def quality_profile(out, gates, Q, bl, mass, target, indeterminate, conf, ident) -> dict:
    """
    Translate gate results into plain-language reasons, each with a severity and the DIRECTION it bends
    the verdict. Severity: 1 caution (read the reason), 2 weak (valuation counts one notch less in the
    combined signal), 3 unreliable (valuation ignored in the combined signal).
    """
    iss = []
    add = lambda sev, code, title, plain, lean="": iss.append(dict(sev=sev, code=code, title=title, plain=plain, lean=lean))
    if not gates["C"]["ok"]:
        add(3, "C", "Engine check failed", "The simulation did not reproduce its own closed-form mean -- treat the "
            "numbers as broken for this stock.")
    if not out["sanity_1f"]["ok"]:
        add(3, "1F", "Earnings jump looks like a data issue", "Year-1 base EPS is 2.5x or more of trailing EPS -- "
            "usually a one-off, a restatement or a units problem in the source data.", "optimistic")
    if out.get("trap_flags"):
        traps_s = ", ".join(x.replace("_", " ").title() for x in out["trap_flags"])
        add(2, "TRAP", f"Value-trap guardrail ({traps_s})",
            "Cycle/earnings/smart-money risk detected — mechanical BUY/ACCUMULATE is capped until resolved.", "optimistic")
    if out.get("uncertainty") == "WIDE":
        add(1, "UNC", "Wide fundamental uncertainty",
            "Margin volatility, low cash conversion, leverage, or short history makes the fair-value range wider.")
    _sn_px = float((out.get("snapshot") or {}).get("price", np.nan))
    if np.isfinite(_sn_px) and _sn_px > 0 and np.isfinite(Q.get("P50", np.nan)):
        _p50_rat = float(Q["P50"]) / _sn_px
        if _p50_rat > 4.0 or _p50_rat < 0.25:
            add(2, "EXTREME", "Extreme P50 vs CMP ratio (>4x or <0.25x)",
                f"Median scenario P50 ({Q['P50']:,.0f}) sits {_p50_rat:.2f}x CMP ({_sn_px:,.0f}) -- check units, splits, or one-off earnings.",
                "optimistic" if _p50_rat > 4.0 else "pessimistic")
    if out.get("early_turnaround"):
        add(0, "TURN", "Early turnaround in weak sector",
            "PIT sales/PAT acceleration + institutional accumulation in a depressed sector — wait for Stage-2 trend confirmation.")
    if not gates["B"]["ok"]:
        if mass < target:
            add(1, "B", "Upside case much bigger than downside", "The bull scenario sits far further above base than "
                "the bear sits below, so part of the value comes from the bull case.", "optimistic")
        else:
            add(1, "B", "Downside case dominates", "The bear scenario sits far further below base than the bull sits "
                "above, so the verdict leans on the bear case.", "pessimistic")
    if indeterminate:
        add(2, "MULT", "Price above anything its history supports", "Today's multiple is above any level in the "
            "stock's own 5-year record and the durable re-rating test failed (share gains + ROCE >= 20% + cash "
            "conversion). If the re-rating is real, this verdict is too harsh.", "pessimistic")
    elif gates["D"]["triggered"] and out["multiple"].get("precedence"):
        add(0, "D", "Bull case capped just below today's multiple", "The stock trades at or above its fair multiple "
            "and the durable re-rating test failed, so the model does not pay more than today's multiple -- value "
            "has to come from earnings growth.")
    elif gates["D"]["triggered"]:
        add(1, "D", "De-rating call", "Today's multiple is above even the bull case: the verdict needs the multiple "
            "to fall. If the market keeps paying it, the verdict is too harsh.", "pessimistic")
    if out.get("knob_dependent"):
        add(1, "P4", "Close to a verdict boundary", "A reasonable change in one assumption (hurdle, correlation or "
            "anchor weight) moves it into the next verdict.")
    if ident == "COMMODITY":
        add(1, "CYC", "Commodity: indicative only", "Valued on mid-cycle (normalized) earnings; v4.1 keeps this "
            "track indicative until it is validated.")
    if out.get("f2_deviation"):
        add(1, "F2", "Recent losses: bear case floored", "The worst recent run-rate was a loss; the bear branch stops "
            "at a small profit / book value because EPS x PE is meaningless below zero.", "optimistic")
    m_ = out["multiple"]
    _hist_anc = m_.get("historical_anchor", np.nan)
    if np.isfinite(m_.get("spot", np.nan)) and np.isfinite(_hist_anc) and _hist_anc > 0 and m_["spot"] < 0.8 * _hist_anc:
        add(1, "REV", "Trading below historical multiple anchor", f"Today's {m_['kind']} of {m_['spot']:.1f}x is well below "
            f"its { _hist_anc:.1f}x historical own/peer anchor. Verify whether the discount is a temporary cycle trough "
            "or a structural de-rating.", "optimistic")
    if out.get("data_fallback"):
        add(2, "DATA", "Scenario data missing", "Bear/bull margins were not in the source data; scenarios fell back "
            "to +/-30% of base.")
    if conf == "LOW":
        add(1, "DATA", "Limited history", "Fewer than 5 annual years, 3 years of multiple history, 5 peers or "
            "8 quarters -- bands are wider and less certain.")
    sev = max([i["sev"] for i in iss], default=0)
    leans = [i["lean"] for i in iss if i["sev"] >= 1 and i["lean"]]
    opt, pes = leans.count("optimistic"), leans.count("pessimistic")
    lean = ("may be too optimistic" if opt > pes else "may be too harsh" if pes > opt else
            "mixed" if opt else "")
    main = sorted([i for i in iss if i["sev"] >= 1], key=lambda i: -i["sev"])
    icon, grade = QUALITY[sev]
    return dict(sev=sev, icon=icon, grade=grade, lean=lean, issues=iss,
                note=(main[0]["title"] + (f" (+{len(main) - 1} more)" if len(main) > 1 else "")) if main else "")


def signal_bucket(vb: str, sev: int) -> str:
    """Valuation bucket as used by the combined signal: weak -> one notch toward HOLD, unreliable -> ignored."""
    if sev >= 3 or vb not in VAL_BUCKETS:
        return "NOT VALUED"
    if sev == 2:
        return {"BUY": "ACCUMULATE", "ACCUMULATE": "HOLD", "HOLD": "HOLD", "REDUCE": "HOLD", "SELL": "REDUCE"}[vb]
    return vb


def summary_row(res: dict) -> dict:
    """Flat row for the snapshot table."""
    row = dict(ticker=res.get("ticker"), status=res.get("status"), reason=res.get("reason", ""),
               identity=res.get("identity", ""), label=res.get("label", ""))
    if res.get("status") != "OK":
        return row
    d, m = res["dist"], res["multiple"]
    bl = res.get("blends") or {}
    exp = res.get("expectations") or {}
    v3c = res.get("v3_cycle") or {}
    cc_ = res.get("capital_cycle") or {}
    sn = res.get("snapshot") or {}
    row.update(rating=res["rating"], verdict_raw=res.get("verdict_raw", ""), provisional=res.get("provisional", ""),
               track=res.get("track", ""), uncertainty=res.get("uncertainty", ""),
               cmp_pct=round(d["cmp_pct"], 1), price=sn.get("price", np.nan),
               bear_blend=round(float(bl["bear"]), 2) if np.isfinite(bl.get("bear", np.nan)) else np.nan,
               base_blend=round(float(bl["base"]), 2) if np.isfinite(bl.get("base", np.nan)) else np.nan,
               bull_blend=round(float(bl["bull"]), 2) if np.isfinite(bl.get("bull", np.nan)) else np.nan,
               p10=d["P10"], p50=d["P50"], p90=d["P90"], confidence=res["confidence"],
               gates_ok=res["gates_ok"], derating=res["gates"]["D"]["triggered"],
               knob_dependent=res.get("knob_dependent", False), cagr_bear=res["cagr"]["bear"],
               cagr_base=res["cagr"]["base"], cagr_bull=res["cagr"]["bull"], hurdle=res["hurdle"],
               spot_mult=m["spot"], bear_mult=m["bear"], base_mult=m["base"], bull_mult=m["bull"],
               own_5y_med=m.get("own_5y_median", np.nan), peer_med=m.get("peer_median", np.nan),
               mult_kind=m["kind"], rerating_pass=bool(m.get("rerating_test", False)),
               roic_op=round(float(sn["roic_op"]) * 100, 1) if np.isfinite(sn.get("roic_op", np.nan)) else np.nan,
               wacc=round(float(sn["wacc"]) * 100, 2) if np.isfinite(sn.get("wacc", np.nan)) else np.nan,
               ev_ebitda=round(float(sn["ev_ebitda"]), 1) if np.isfinite(sn.get("ev_ebitda", np.nan)) else np.nan,
               implied_metric=round(float(exp["implied"]) * 100, 1) if np.isfinite(exp.get("implied", np.nan)) else np.nan,
               delivered_metric=round(float(exp["delivered"]) * 100, 1) if np.isfinite(exp.get("delivered", np.nan)) else np.nan,
               expectations_gap_pp=exp.get("gap_pp", np.nan),
               exp_metric_kind=exp.get("metric_kind", ""),
               cf_upside_pct=res.get("cf_upside_pct", np.nan),
               v3_state=v3c.get("state", ""),
               cap_cycle_state=cc_.get("cap_cycle_state", ""),
               trap_flags=";".join(res.get("trap_flags") or []),
               rerate_flags=";".join(res.get("rerate_flags") or []),
               early_turnaround=bool(res.get("early_turnaround", False)),
               q_sev=res["quality"]["sev"], q_icon=res["quality"]["icon"], q_grade=res["quality"]["grade"],
               q_note=res["quality"]["note"], q_lean=res["quality"]["lean"],
               q_issues=json.dumps([[i["sev"], i["title"], i["lean"]] for i in res["quality"]["issues"]]),
               e_widened=round(res.get("e_widened", 1.0), 2),
               band_k_lo=round(res.get("band", {}).get("k_lo", 1.0), 4),
               band_k_hi=round(res.get("band", {}).get("k_hi", 1.0), 4),
               band_lo_why=(res.get("band", {}).get("widest") or [None, None])[0],
               band_hi_why=(res.get("band", {}).get("widest") or [None, None])[1],
               hist_base_mult=round(float(m["historical_anchor"]), 2) if np.isfinite(m.get("historical_anchor", np.nan)) else np.nan,
               implied_cap_yrs=exp.get("implied_cap_years", np.nan),
               iroic_3y=round(float(sn["iroic_3y"]) * 100, 1) if np.isfinite(sn.get("iroic_3y", np.nan)) else np.nan,
               cyclical_peak_guard=bool(m.get("cyclical_peak_guard", False)),
               earnings_quality_cliff=bool(res.get("earnings_quality_cliff", False)),
               accrual_ratio=res.get("accrual_ratio", np.nan),
               pivot_stage=res.get("pivot_stage", ""),
               clean_pivot=bool(res.get("clean_pivot", False)),
               pivot_cash_flag=res.get("pivot_cash_flag", ""),
               cap_tier=m.get("cap_tier", ""),
               near_zero_eps_guard=bool(m.get("near_zero_eps_guard", False)),
               top250_ranking_caveat=bool(res.get("top250_ranking_caveat", False)),
               weak_smallcap_avoid=bool(res.get("weak_smallcap_avoid", False)),
               confirmed_2q_pat_fall=bool(res.get("confirmed_2q_pat_fall", False)),
               cyclical_low_pe_mirage=bool(res.get("cyclical_low_pe_mirage", False)),
               trough_conviction_score=int(res.get("trough_conviction_score", 0)),
               high_conviction_trough=bool(res.get("high_conviction_trough", False)),
               impg_tilt_23=res.get("impg_tilt_23", 1.0),
               grid=json.dumps([round(x, 2) for x in res["grid"]]))
    return row


def band_from_grid(grid, price, k_lo=1.0, k_hi=1.0):
    """
    Percentile band at today's price from a stored distribution. Each band run moved the fair-value
    distribution by a factor k (ratio of medians); a fair value k times higher puts today's price at
    the percentile of price / k. Returns (p_lo, p, p_hi).
    """
    g = np.asarray(grid, float)
    at = lambda x: float(np.interp(x, g, np.arange(1, 100), left=0.5, right=99.5))
    k_lo = k_lo if np.isfinite(k_lo) and k_lo > 0 else 1.0
    k_hi = k_hi if np.isfinite(k_hi) and k_hi > 0 else 1.0
    p = at(price)
    return min(p, at(price / max(k_hi, 1.0))), p, max(p, at(price / min(k_lo, 1.0)))


def rating_from_grid(grid, price, gates_ok, confidence, identity, label_if_unrated=None, bear_blend=None):
    """Re-percentile a stored distribution at today's price (the table uses this)."""
    g = np.asarray(grid, float)
    pct = float(np.interp(price, g, np.arange(1, 100), left=0.5, right=99.5))
    if label_if_unrated:
        if (not gates_ok) and bear_blend is not None and np.isfinite(bear_blend) and price <= float(bear_blend):
            s = str(label_if_unrated)
            if "gate " in s:
                gate_part = s.split("gate ", 1)[1].rstrip(")")
                gate_tokens = {tok.strip() for tok in gate_part.split(",") if tok.strip()}
                if gate_tokens and gate_tokens <= {"A", "B"}:
                    vb = val_bucket(pct)
                    if vb in ("BUY", "ACCUMULATE"):
                        return pct, f"{vb}* (<Bear · gate {gate_part})"
        return pct, label_if_unrated
    v = _verdict(pct, confidence, gates_ok)
    return pct, v + (" · INDICATIVE" if identity == "COMMODITY" else "")


# ----------------------------------------------------------------------------
# five-way valuation verdict and the combined technical x valuation signal
# ----------------------------------------------------------------------------
VAL_BUCKETS = ["BUY", "ACCUMULATE", "HOLD", "REDUCE", "SELL"]


def val_bucket(pct: float) -> str:
    """v4.1 ladder on the CMP percentile, always one of five (gate status is reported separately)."""
    if not np.isfinite(pct):
        return ""
    return "BUY" if pct < 20 else "ACCUMULATE" if pct < 40 else "HOLD" if pct < 70 else "REDUCE" if pct < 88 else "SELL"


def combined_signal(tech_buy: bool, below_both: bool, vb: str) -> tuple[str, str]:
    """
    BUY / HOLD / SELL from technicals x valuation.
      technical +  : forensics action BUY NOW (Gate 1 trend + GO volume anchor, no near overhang)
      technical -  : close below both the 50- and 200-day averages (backtested negative)
      cheap = BUY/ACCUMULATE, fair = HOLD, expensive = REDUCE/SELL
    The technical side carries the 10-year evidence, so an expensive valuation can downgrade a
    technical BUY to HOLD but never flip it to SELL, and a cheap stock in a broken trend is HOLD,
    not BUY (no falling knives). Without a valuation the signal is technical-only.
    """
    tech = "+" if tech_buy else "-" if below_both else "0"
    if vb not in VAL_BUCKETS:
        return {"+": "BUY", "-": "SELL", "0": "HOLD"}[tech], "technicals only (no valuation)"
    cheap, fair = vb in ("BUY", "ACCUMULATE"), vb == "HOLD"
    if tech == "+":
        sig = "BUY" if (cheap or fair) else "HOLD"
    elif tech == "-":
        sig = "HOLD" if cheap else "SELL"
    else:
        sig = "SELL" if vb == "SELL" else "HOLD"
    why = {"+": "technical BUY NOW", "0": "technical neutral", "-": "below 50 & 200 DMA"}[tech]
    return sig, f"{why} x valuation {vb}"

