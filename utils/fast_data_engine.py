import yfinance as yf
import pandas as pd
import numpy as np
import os
import time
import streamlit as st
from datetime import datetime, timedelta, timezone
from utils.volume_analysis import get_combined_volume_signal
from utils.scoring import calculate_trend_metrics, calculate_scores
from utils.data_engine import get_stock_info
from utils.yf_safe import safe_history, safe_download
import concurrent.futures
import glob

CACHE_FILE_CSV       = "data/nifty500_cache.csv"
FUNDAMENTALS_CACHE   = "data/fundamentals_cache.csv"   # written by fetch_fundamentals.py (bi-weekly)

# Fundamental columns that the bi-weekly cache owns.
# These are merged over the parquet which only has price-derived data.
_FUND_COLS = [
    'pe', 'forwardPE', 'pegRatio', 'pb',
    'roe', 'roa', 'profitMargins', 'grossMargins', 'operatingMargins', 'ebitdaMargins',
    'revenueGrowth', 'earningsGrowth', 'earningsQuarterlyGrowth',
    'debtToEquity', 'marketCap', 'beta',
    'earningsQuality', 'earningsTrend',
    'name', 'sector', 'sector_granular', 'fund_last_updated', 'fund_source',
]

# Columns that legitimately hold text; everything else exchanged between the
# caches and yfinance is numeric and must come back out of _safe_update numeric.
_TEXT_COLS = {'ticker', 'name', 'sector', 'sector_granular', 'industry',
              'summary', 'fund_last_updated', 'fund_source', 'trend_signal', 'dna_signal'}


def _recommendation_for(overall) -> str:
    try:
        v = float(overall)
    except (TypeError, ValueError):
        return "AVOID"
    if not np.isfinite(v):
        return "AVOID"
    return "BUY" if v >= 7.5 else "HOLD" if v >= 5.0 else "AVOID"


def _sector_pe_medians(df: pd.DataFrame) -> dict:
    if 'pe' not in df.columns or 'sector' not in df.columns:
        return {}
    core_df = df[df["extended"] != True] if "extended" in df.columns else df
    pe_numeric = pd.to_numeric(core_df['pe'], errors='coerce').replace([np.inf, -np.inf], np.nan)
    pe_numeric = pe_numeric.where((pe_numeric > 0) & (pe_numeric < 500))
    return core_df.assign(pe=pe_numeric).groupby('sector')['pe'].median().to_dict()


def _recompute_scores(df: pd.DataFrame, tickers_to_update) -> pd.DataFrame:
    """Recompute pillar scores and recommendation for updated tickers when score columns exist."""
    if df.empty or tickers_to_update is None or len(tickers_to_update) == 0 or 'trend_score' not in df.columns:
        return df
    sector_pe = _sector_pe_medians(df)
    df_idx = df.drop_duplicates(subset=['ticker'], keep='last').set_index('ticker')
    for t in tickers_to_update:
        if t not in df_idx.index:
            continue
        row = df_idx.loc[t].to_dict()
        row['ticker'] = t
        sector = row.get('sector', 'Unknown')
        scores = calculate_scores(row, sector_pe_median=sector_pe.get(sector, 20), sector=sector)
        for k, v in scores.items():
            df_idx.loc[t, k] = v
        df_idx.loc[t, 'recommendation'] = _recommendation_for(scores.get('overall', 0))
    return df_idx.reset_index()


def _fallback_parquet_or(default_df: pd.DataFrame) -> pd.DataFrame:
    """Return latest known-good market_master parquet tagged stale_fallback, else default_df tagged stale."""
    prior_files = sorted(glob.glob("data/cache/market_master_*.parquet"))
    for path in reversed(prior_files):
        try:
            fallback_df = pd.read_parquet(path)
            if fallback_df is not None and not fallback_df.empty:
                print(f"[ENGINE] Using fallback cache: {path} ({len(fallback_df)} rows)", flush=True)
                fallback_df.attrs["stale_fallback"] = os.path.basename(path)
                return fallback_df
        except Exception as e:
            print(f"[ENGINE] Fallback parquet unreadable ({path}: {e})", flush=True)
    out = default_df.copy()
    out.attrs["stale_fallback"] = "none"
    return out

def _safe_update(df: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """
    DataFrame.update() in modern pandas raises TypeError instead of silently
    upcasting a column's dtype (e.g. a float64 NaN column receiving a string
    from yfinance). Cast the overlapping columns to object first so the
    in-place update never needs to upcast, then coerce the numeric columns
    back — leaving them as object would crash every downstream median()/
    nlargest()/comparison under pandas' strict object-dtype rules, and
    pd.to_numeric conveniently drops junk like Yahoo's literal 'Infinity'
    sentinel (parsed to inf, stripped to NaN here) in the same pass.
    """
    common = df.columns.intersection(other.columns)
    if len(common):
        df[common] = df[common].astype(object)
    df.update(other)
    for col in common:
        if col in _TEXT_COLS:
            continue
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return df

def _sanitize_price_bars(df: pd.DataFrame, factor: float = 2.5, window: int = 5) -> pd.DataFrame:
    """
    Remove single-bar data-error spikes from an OHLC history.

    yfinance intermittently serves a corrupt bar for a day — a close that is
    a fraction (or multiple) of the real price. Used as a return denominator
    it produces physically-impossible RS/return values: ARIHANT showed a
    +1911% 3-month return / +759% "RS vs Nifty" because one bar ~63 days
    back came through at ~Rs40 when the stock never traded below ~Rs737;
    BATLIBOI's comp_rs was +176% from a ~Rs16 bar vs its real ~Rs80.

    A single outlier barely moves a *centered* rolling median (median of 5
    values ignores one bad one), so any bar that deviates from its local
    median by more than `factor`x — or less than 1/`factor` — is a data
    error and is snapped back to that median. Calibrated against real data:
    the corrupt bars were 5-25x off (ratio <0.2 or >5), while genuine
    volatile movers we must NOT touch — DPABHUSHAN (+41% in a month),
    CPPLUS (+63% in 3 months), CEMPRO (+152%) — all sit within ~1.1x of
    their local median day to day. Indian 20% circuit limits make a real
    single-day 2.5x move impossible, so there is comfortable separation.
    Volume is deliberately NOT sanitized (10x volume spikes are real news).
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in ('Open', 'High', 'Low', 'Close'):
        if col not in out.columns:
            continue
        s = pd.to_numeric(out[col], errors='coerce')
        med = s.rolling(window, center=True, min_periods=1).median()
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = s / med
        bad = (med > 0) & ((ratio > factor) | (ratio < 1.0 / factor))
        if bad.any():
            out[col] = s.where(~bad, med)
    return out


_IST = timezone(timedelta(hours=5, minutes=30))


def get_parquet_cache_path():
    today_str = datetime.now(_IST).strftime("%Y_%m_%d")
    os.makedirs("data/cache", exist_ok=True)
    return f"data/cache/market_master_{today_str}.parquet"

def _merge_fundamentals_cache(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges data/fundamentals_cache.csv (written bi-weekly) into df.
    The parquet only has price-derived columns; the CSV provides PE, ROE, margins, etc.
    After merging, fetch_missing_fundamentals() finds 'pe' already populated and
    skips the 75-second per-restart yf.Ticker().info fetch loop.
    """
    if not os.path.exists(FUNDAMENTALS_CACHE):
        return _overlay_sub_industry(df)
    try:
        fund = pd.read_csv(FUNDAMENTALS_CACHE)
        if 'ticker' not in fund.columns:
            return _overlay_sub_industry(df)

        # Only bring in columns this cache owns; don't clobber live price data
        cols_to_merge = [c for c in _FUND_COLS if c in fund.columns]
        fund = fund[['ticker'] + cols_to_merge].drop_duplicates(subset=['ticker'], keep='last').set_index('ticker')

        df = df.drop_duplicates(subset=['ticker'], keep='last').set_index('ticker')
        overlap = df.index.intersection(fund.index)
        for col in fund.columns:
            if col not in df.columns:
                df[col] = fund[col]
                continue
            vals = fund[col].reindex(overlap)
            if col in _TEXT_COLS:
                keep_new = vals.notna() & ~vals.astype(str).str.strip().isin(["", "nan", "None", "Unknown"])
                df[col] = df[col].astype(object)
                df.loc[overlap[keep_new], col] = vals[keep_new]
            else:
                # Overwrite matched tickers even when the fresh cache explicitly cleared a metric to NaN (e.g. PE on loss)
                df.loc[overlap, col] = pd.to_numeric(vals, errors='coerce').replace([np.inf, -np.inf], np.nan)
        df = df.reset_index()
        if len(overlap) and {'quality', 'value', 'growth', 'overall'} & set(df.columns):
            df = _recompute_scores(df, overlap)

        age_days = ""
        if 'fund_last_updated' in fund.columns:
            latest = fund['fund_last_updated'].dropna().max()
            try:
                from datetime import date
                delta = (date.today() - pd.to_datetime(latest).date()).days
                age_days = f", {delta}d old"
            except Exception:
                pass
        print(f"[ENGINE] Merged bi-weekly fundamentals cache "
              f"({len(fund)} stocks{age_days})", flush=True)
    except Exception as e:
        print(f"[ENGINE] fundamentals_cache merge failed: {e}", flush=True)
    return _overlay_sub_industry(df)


def _overlay_sub_industry(df: pd.DataFrame) -> pd.DataFrame:
    """
    The in-repo Playbook-58 map covers the full universe; the fundamentals
    cache only covers tickers it was built from, which left hundreds of
    stocks with sector_granular = Unknown in the UI and rotation matrix.
    """
    try:
        from utils.nifty1000_list import SUB_INDUSTRY_MAP
        mapped = df['ticker'].map(SUB_INDUSTRY_MAP)
        if 'sector_granular' in df.columns:
            df['sector_granular'] = mapped.fillna(df['sector_granular'])
        else:
            df['sector_granular'] = mapped
    except Exception as e:
        print(f"[ENGINE] sector_granular overlay failed: {e}", flush=True)
    return df


def load_base_fundamentals(live_mode=False):
    """
    Loads base data. Priority: Parquet > CSV > ticker list.
    Always overlays the bi-weekly fundamentals_cache.csv so the parquet
    (which has no PE/ROE from CI live_mode runs) gets fundamental columns
    without a live yfinance fetch.
    """
    parquet_path = get_parquet_cache_path()
    # No snapshot for today's date yet? Use the newest one there is. The EOD run lands around
    # 11:30 pm IST, so for the whole trading day "today's" file did not exist and every new
    # dashboard session fell through to a full Yahoo download of ~1,170 stocks x 14 months
    # (several minutes) just to show the page.
    if not live_mode and not os.path.exists(parquet_path):
        _all = sorted(glob.glob("data/cache/market_master_*.parquet"))
        if _all:
            parquet_path = _all[-1]

    # Try Parquet unless in Live Mode
    if not live_mode and os.path.exists(parquet_path):
        try:
            df = pd.read_parquet(parquet_path)
            if 'ticker' in df.columns:
                return _merge_fundamentals_cache(df)
            print("Parquet cache missing 'ticker' column. Ignoring.")
        except Exception as e:
            print(f"Error loading parquet: {e}")

    # Try CSV (Legacy)
    if os.path.exists(CACHE_FILE_CSV):
        try:
            df = pd.read_csv(CACHE_FILE_CSV)
            required = ['ticker', 'name', 'sector']
            if all(col in df.columns for col in required):
                return _merge_fundamentals_cache(df)
        except Exception as e:
            print(f"Error loading CSV: {e}")

    # Fallback: bare ticker list (reloaded fresh so EOD sync_liquid_universe updates take effect immediately)
    from utils.nifty1000_list import load_nifty1000_tickers, get_sub_industry_mapping
    from utils.sector_mapping import consolidate_sector
    _tickers = load_nifty1000_tickers()
    _sub_map = get_sub_industry_mapping()
    df = pd.DataFrame({'ticker': _tickers})
    # sector_granular keeps the raw Playbook-58 label (used by the rotation
    # matrix); 'sector' must go through consolidate_sector() to land in one
    # of the ~25 broad buckets — skipping that step is what fragmented the
    # "Sector Rotation" panel into single-stock groups like "Automobiles"
    # sitting alongside the properly-consolidated "Auto" bucket.
    df['sector_granular'] = df['ticker'].map(_sub_map).fillna("Unknown")
    df['sector'] = df['sector_granular'].map(consolidate_sector)
    try:
        from utils import extended as _ext_names
        _eq_names = _ext_names.eq_symbols()
        df['name'] = df['ticker'].map(_eq_names).fillna(df['ticker'])
    except Exception:
        df['name'] = df['ticker']
    return _merge_fundamentals_cache(df)

def fetch_missing_fundamentals(df):
    """
    Scans for stocks with missing fundamentals (PE, ROE, etc.) and fetches them via threads.
    Ensures ACCURACY over speed.
    """
    if df.empty: return df
    
    # Initialize PE if missing
    if 'pe' not in df.columns: df['pe'] = np.nan
    
    # Identify missing PE or unknown sector
    # We want to be aggressive: fetch if PE is missing or 0.
    mask = (df['pe'].isna()) | (df['pe'] == 0) | (df.get('sector', pd.Series(['Unknown']*len(df), index=df.index)) == "Unknown")
    
    if 'ticker' in df.columns:
        missing = df[mask]['ticker'].unique().tolist()
    else:
        return df

    if not missing: return df
    
    # 🕵️ BOOBY TRAP: log how many stocks need fundamental fetch — hints at run duration
    print(f"[ENGINE] fetch_missing_fundamentals: {len(missing)} stocks missing PE/sector. Fetching via 3 workers...", flush=True)
    try:
        st.toast(f"Deep scanning {len(missing)} stocks... (Accuracy Mode)", icon="🕵️")
    except Exception:
        pass  # headless mode, ignore

    
    new_data = []
    # ✅ FIX: Reduced workers 20→3 to avoid Yahoo Finance rate limiting on GitHub Actions
    # Sequential-ish fetching with small delay prevents 401 Invalid Crumb cascade
    def _fetch_with_delay(ticker):
        time.sleep(0.3)  # Stagger requests to avoid rate limits
        return get_stock_info(ticker)
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(_fetch_with_delay, t): t for t in missing}
        for f in concurrent.futures.as_completed(futures):
            try:
                res = f.result()
                if res:
                    res['ticker'] = futures[f]
                    new_data.append(res)
            except: pass
                
    if new_data:
        update_df = pd.DataFrame(new_data).drop_duplicates(subset=['ticker'], keep='last')
        allowed = [c for c in _FUND_COLS if c in update_df.columns]
        update_df = update_df[['ticker'] + allowed].set_index('ticker')
        for col in allowed:
            if col in _TEXT_COLS:
                bad = update_df[col].astype(str).str.strip().isin(["", "nan", "None", "Unknown"])
                update_df.loc[bad, col] = np.nan
            else:
                num = pd.to_numeric(update_df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
                if col in ('pe', 'forwardPE', 'marketCap', 'pb', 'beta'):
                    num = num.where(num > 0)
                update_df[col] = num

        df = df.drop_duplicates(subset=['ticker'], keep='last').set_index('ticker')
        df = _safe_update(df, update_df)
        for col in update_df.columns:
            if col not in df.columns:
                df[col] = update_df[col]

        df = df.reset_index()

        # Recompute pillar scores and recommendation for freshly-fetched stocks.
        try:
            df = _recompute_scores(df, set(update_df.index))
        except Exception as e:
            print(f"[ENGINE] Score recomputation after fundamental fetch failed: {e}")

    return df

def fetch_and_process_market_data(tickers, fundamental_df, live_mode=False, update_ath=False, save=True, price_source=None):
    """
    Vectorized fetch of price data for all tickers + merging with fundamentals.
    save=False: compute rows for a few tickers on demand (utils/extended.py) -- no coverage gate, no
    parquet write, so it can never replace or pollute the day's snapshot.
    """
    # 0. Ensure Fundamentals: NEVER run 147+ synchronous yf.Ticker().info calls during Streamlit UI boot
    # when the bi-weekly `data/fundamentals_cache.csv` is already merged (stocks still missing PE are
    # loss-making/newly-listed and caused 3-minute startup freezes & Streamlit Cloud healthz timeouts).
    if not live_mode and not os.path.exists(FUNDAMENTALS_CACHE):
        fundamental_df = fetch_missing_fundamentals(fundamental_df)
    elif not live_mode:
        print("[ENGINE] fundamentals_cache.csv present — skipping blocking fetch_missing_fundamentals on UI boot", flush=True)
    else:
        print("[ENGINE] live_mode=True — skipping fetch_missing_fundamentals (PE not needed for signals)", flush=True)
    
    # If not live mode, and fundamental_df already has computed metrics like 'currentPrice', we just return it!
    # Because loading from Parquet already restores full computed state.
    # CRITICAL FIX: Ensure 'trend_signal' and 'dna_signal' truly exist to prevent GUI KeyErrors.
    if not live_mode and not fundamental_df.empty:
        required_cols = ['currentPrice', 'trend_signal', 'dna_signal']
        if all(col in fundamental_df.columns for col in required_cols):
            return fundamental_df
    
    if not tickers:
        return fundamental_df
    if not tickers:
        return fundamental_df

    print(f"[FAST ENGINE] Fetching data for {len(tickers)} stocks...")
    
    # 1. Bulk Fetch History (1 Year) — retry-with-backoff + coverage check
    # (utils.yf_safe), since a single transient Yahoo blip here used to
    # silently produce a partial-to-empty history_data with no retry, and
    # everything downstream (parquet cache, portfolio engine, sector
    # rotation, breadth/mood history) trusted it as if it were a full fetch.
    try:
        from utils.simba import HISTORY_DAYS
        nifty = safe_history("^NSEI", start=(pd.Timestamp.today().normalize()
                                             - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d"), source=price_source)
        if nifty is not None and not nifty.empty:
            nifty = nifty.copy()
            if getattr(nifty.index, "tz", None) is not None:
                nifty.index = nifty.index.tz_localize(None)
            nifty.index = nifty.index.normalize()
            nifty = nifty[~nifty.index.duplicated(keep="last")].sort_index()
            if len(nifty) > 63 and nifty['Close'].iloc[-63] > 0:
                curr_nifty = nifty['Close'].iloc[-1]
                old_nifty = nifty['Close'].iloc[-63]
                nifty_3m_ret = ((curr_nifty - old_nifty) / old_nifty) * 100
        else:
            nifty = pd.DataFrame()

        # ✅ FIX: threads=False prevents 20-thread storm that triggers Yahoo 401s on CI
        # Batch download is still fast (single HTTP session, vectorized)
        print(f"[ENGINE] Starting yf.download for {len(tickers)} tickers...", flush=True)
        # ~14 months, not 1y: SIMBA's Ghoomega dormancy test needs the 150-day
        # average 120 bars back and Mansfield RS a 250-bar mean (utils/simba.py).
        from utils.simba import HISTORY_DAYS
        _hist_start = (pd.Timestamp.today().normalize() - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
        history_data = safe_download(
            tickers,
            start=_hist_start,
            interval="1d",
            group_by='ticker',
            threads=False,      # <-- KEY FIX: avoid parallel request storm
            auto_adjust=True,
            min_coverage=0.5,   # below this, treat the whole attempt as failed and retry
            source=price_source,  # None: NSE's files first (utils/yf_safe.py); "yahoo": the dashboard's Live Mode
            # on-demand rows (save=False) run while a page is loading: one attempt, no 8 s + 16 s back-off
            **({} if save else {"retries": 1}),
        )
        if history_data is None or history_data.empty:
            raise RuntimeError("yf.download returned no usable data after retries")
        # 🕵️ BOOBY TRAP: log download result structure
        print(f"[ENGINE] yf.download complete. Shape={history_data.shape}, "
              f"MultiIndex={isinstance(history_data.columns, pd.MultiIndex)}, "
              f"Cols preview={list(history_data.columns[:4]) if not isinstance(history_data.columns, pd.MultiIndex) else list(history_data.columns.levels[0][:4])}",
              flush=True)
    except Exception as e:
        # ✅ Graceful degradation: fall back to last known good snapshot when save=True
        print(f"[ENGINE] yfinance download failed ({e}), falling back to cached snapshot")
        try:
            st.error(f"Failed to fetch market data: {e}")
        except Exception:
            pass
        _fb = _fallback_parquet_or(fundamental_df)
        _tag = _fb.attrs.get("stale_fallback")
        if save:
            _fb = _merge_fundamentals_cache(_fb)
            if _tag is not None:
                _fb.attrs["stale_fallback"] = _tag
        return _fb

    processed_rows = []

    # Nifty 500 for SIMBA's Mansfield RS (the document's benchmark); Nifty 50 if unavailable.
    simba_bench = None
    try:
        from utils.simba import BENCH, HISTORY_DAYS
        _b = safe_history(BENCH, start=(pd.Timestamp.today().normalize()
                                        - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d"), source=price_source)
        if _b is None or _b.empty:
            _b = nifty
        if _b is not None and not _b.empty:
            simba_bench = _b["Close"].copy()
            if getattr(simba_bench.index, "tz", None) is not None:
                simba_bench.index = simba_bench.index.tz_localize(None)
    except Exception as e:
        print(f"[ENGINE] SIMBA benchmark unavailable ({e}) -- Mansfield RS will be blank")

    # Pre-calculate sector medians for scoring
    # NB: 'pe' can carry non-numeric junk (e.g. Yahoo's literal 'Infinity'
    # sentinel for near-zero EPS); coerce so groupby().median() can't raise.
    sector_pe = {}
    if 'pe' in fundamental_df.columns and 'sector' in fundamental_df.columns:
        core_fdf = fundamental_df[fundamental_df["extended"] != True] if "extended" in fundamental_df.columns else fundamental_df
        pe_numeric = pd.to_numeric(core_fdf['pe'], errors='coerce').replace([np.inf, -np.inf], np.nan)
        pe_numeric = pe_numeric.where((pe_numeric > 0) & (pe_numeric < 500))
        sector_pe = core_fdf.assign(pe=pe_numeric).groupby('sector')['pe'].median().to_dict()

    # 2. Process each ticker (CPU bound, but fast)
    total_tickers = len(tickers)
    
    # Create lookup for fundamentals
    fund_lookup = (
        fundamental_df.drop_duplicates(subset=['ticker'], keep='last').set_index('ticker').to_dict('index')
        if not fundamental_df.empty else {}
    )

    # All-time highs (data/ath_levels.csv, seeded by seed_ath.py). Read here;
    # written back only by the EOD engine (update_ath=True) -- see below.
    try:
        from utils.ath import load_ath, ath_breakout, save_ath
        ath_rows, ath_updates = load_ath(), {}
    except Exception:
        ath_rows, ath_updates = {}, {}

    _loop_errors: dict = {}
    _last_bars: list = []
    for ticker in tickers:
        try:
            # Extract Ticker Data
            # Note: yfinance multi-level column structure [Ticker, Feature] or just Feature if 1 ticker
            if total_tickers > 1:
                if not isinstance(history_data.columns, pd.MultiIndex) or ticker not in history_data.columns.get_level_values(0):
                    continue
                df = history_data[ticker].dropna(subset=["Close"])
            else:
                # one ticker: newer yfinance still returns [Ticker, Field] columns for a list input
                _h = history_data
                if isinstance(_h.columns, pd.MultiIndex):
                    _lv0 = _h.columns.get_level_values(0)
                    _h = _h[ticker] if ticker in _lv0 else _h.droplevel(1 if "Close" in _lv0 else 0, axis=1)
                df = _h.dropna(subset=["Close"])

            df = df[pd.to_numeric(df["Close"], errors="coerce") > 0]
            if df.empty or len(df) < 20:
                continue

            # Scrub corrupt single-bar price spikes BEFORE any metric reads
            # df['Close'] — protects returns, comp_rs (RS vs Nifty), MAs,
            # 52-week high/low and volatility in one place. Without this a
            # single bad Yahoo bar produced absurd RS like ARIHANT +759%.
            df = _sanitize_price_bars(df)
            if getattr(df.index, "tz", None) is not None:
                df = df.copy()
                df.index = df.index.tz_localize(None)

            _row_bar = pd.Timestamp(df.index[-1]).normalize()
            _last_bars.append(_row_bar)
            # Get existing fundamentals (Sector, PE, Name, etc.) — copy so fund_lookup is never mutated
            base_data = dict(fund_lookup.get(ticker, {}))
            base_data['_bar_date'] = _row_bar
            # Ensure ticker and name exist
            base_data['ticker'] = ticker
            if not base_data.get('name'):
                base_data['name'] = ticker
            if not base_data.get('sector'):
                base_data['sector'] = "Unknown"

            # --- CALCULATE LIVE METRICS ---

            # 1. Price metrics
            current_price = float(df['Close'].iloc[-1])
            prev_close = float(df['Close'].iloc[-2]) if len(df) > 1 else current_price
            change_p = ((current_price - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

            base_data['currentPrice'] = current_price
            base_data['price'] = current_price # Alias
            base_data['previousClose'] = prev_close
            base_data['change_p'] = change_p

            # 1b. Multi-period Returns
            def calc_return(days):
                # `days` sessions back is iloc[-(days + 1)]; iloc[-days] made every period one
                # session short (the "1-week" return covered 4 sessions).
                if days > 0 and len(df) > days:
                    old_price = float(df['Close'].iloc[-(days + 1)])
                    if old_price > 0:
                        return ((current_price - old_price) / old_price) * 100
                return np.nan

            base_data['return_1w'] = calc_return(5)
            base_data['return_1m'] = calc_return(21)
            base_data['return_3m'] = calc_return(63)
            base_data['return_6m'] = calc_return(126)
            base_data['return_1y'] = calc_return(252) if len(df) > 252 else calc_return(len(df) - 1)

            # 2. Moving Averages & Highs (clear stale values before recomputing from bars)
            base_data['fiftyDayAverage'] = (
                float(df['Close'].rolling(50).mean().iloc[-1]) if len(df) >= 50 else np.nan
            )
            base_data['twoHundredDayAverage'] = (
                float(df['Close'].rolling(200).mean().iloc[-1]) if len(df) >= 200 else np.nan
            )

            # a calendar year, not 252 rows: NSE trades ~248 sessions a year, so 252 rows reached back past
            # the 52-week mark (CDSL on 20 Nov 2026 picked up the 20 Nov 2025 high) -- TradingView uses the calendar
            _yr = df[df.index > df.index[-1] - pd.Timedelta(days=365)] if isinstance(df.index, pd.DatetimeIndex) else df.iloc[-252:]
            high_52 = float(_yr['High'].max())
            low_52 = float(_yr['Low'].min())

            base_data['fiftyTwoWeekHigh'] = high_52 if np.isfinite(high_52) and high_52 > 0 else np.nan
            base_data['fiftyTwoWeekLow'] = low_52 if np.isfinite(low_52) and low_52 > 0 else np.nan
            base_data['dist_52w'] = ((current_price - high_52) / high_52) * 100 if np.isfinite(high_52) and high_52 > 0 else np.nan

            # 2b. Fresh 52-week-high breakout (Trend Scanner "Breakout" tag;
            # definition and backtest in utils/breakout_tags.py)
            try:
                from utils.breakout_tags import hi52_breakout, squeeze_release
                base_data.update(hi52_breakout(df))
                base_data.update(squeeze_release(df))
            except Exception:
                pass
            # 2b'. SIMBA Ghoomega / Machayega / Bachayega fields (Trend Scanner
            # SIMBA tab; utils/simba.py)
            try:
                from utils.simba import chart_signals as _simba_signals
                _sdf = df
                if getattr(_sdf.index, "tz", None) is not None:
                    _sdf = _sdf.copy()
                    _sdf.index = _sdf.index.tz_localize(None)
                base_data.update(_simba_signals(_sdf, simba_bench))
            except Exception:
                pass
            # 2c. Structural forensics (Technicals tab; utils/forensics.py,
            # evidence in analysis/FORENSICS_VERDICT.md)
            try:
                from utils.forensics import snapshot as _fx_snapshot
                base_data.update(_fx_snapshot(df))
            except Exception:
                pass
            if ath_rows:
                try:
                    _ath, _row = ath_breakout(df, ath_rows.get(ticker))
                    base_data.update(_ath)
                    if _row is not None:
                        ath_updates[ticker] = _row
                except Exception:
                    pass
            
            # 3. Volume Metrics (VPT + A/D)
            if 'Volume' in df.columns:
                vol_sig = get_combined_volume_signal(
                    df['High'], df['Low'], df['Close'], df['Volume']
                )
                base_data['volume_signal_score'] = vol_sig['combined_score']
                base_data['volume_signal_text'] = vol_sig['combined_signal']
                base_data['volume_score'] = vol_sig['combined_score'] # Alias for sorting
                
                # Avg Volume & robust rolling MEDIAN daily turnover (Rs Cr) — immune to single-day spike bias
                _v50 = pd.to_numeric(df['Volume'].iloc[-50:], errors='coerce').dropna()
                base_data['averageVolume'] = int(_v50.mean()) if len(_v50) else 0
                _turn_cr = (
                    pd.to_numeric(df['Close'], errors='coerce') * pd.to_numeric(df['Volume'], errors='coerce') / 1e7
                ).dropna()
                base_data['med_turn_20d_cr'] = round(float(_turn_cr.iloc[-20:].median()), 2) if len(_turn_cr) >= 5 else np.nan
                base_data['med_turn_60d_cr'] = round(float(_turn_cr.iloc[-60:].median()), 2) if len(_turn_cr) >= 5 else np.nan

                # Up/Down Volume Ratio (50 Days)
                if len(df) >= 50:
                    price_change = df['Close'].diff()
                    up_sum = float(df['Volume'].where(price_change > 0, 0).fillna(0).iloc[-50:].sum())
                    dn_sum = float(df['Volume'].where(price_change < 0, 0).fillna(0).iloc[-50:].sum())
                    if dn_sum > 0:
                        base_data['ud_ratio'] = round(up_sum / dn_sum, 2)
                    elif up_sum > 0:
                        base_data['ud_ratio'] = 5.0
                    else:
                        base_data['ud_ratio'] = 1.0
                else:
                    base_data['ud_ratio'] = 1.0
                    
                # Volume Badge Signal for UI
                if base_data.get('ud_ratio', 1.0) > 1.2:
                    base_data['vol_badge'] = "🟢 ⬆️ U/D > 1.2"
                elif base_data.get('ud_ratio', 1.0) < 0.8:
                    base_data['vol_badge'] = "🔴 ⬇️ U/D < 0.8"
                else:
                    base_data['vol_badge'] = "🟡 ➖ Neutral"

            # 4. Trend Metrics (Rely on utils/scoring which handles the logic)
            trends = calculate_trend_metrics(base_data)
            base_data.update(trends)
            
            # 5. Full Scoring (4-Pillar)
            sector = base_data.get('sector', 'Unknown')
            median_pe = sector_pe.get(sector, 20)
            scores = calculate_scores(base_data, sector_pe_median=median_pe, sector=sector)
            base_data.update(scores)
            
            # 6. OptComp-V22 Composite RS
            # (10% 1W, 50% 1M, 40% 3M vs Nifty)
            idx = len(df) - 1
            comp_rs = rs_1w = rs_1m = rs_3m_val = np.nan
            if not nifty.empty and idx >= 63:
                _last = pd.Timestamp(df.index[-1])
                if getattr(_last, "tzinfo", None) is not None:
                    _last = _last.tz_localize(None)
                _last = _last.normalize()
                nifty_idx = min(int(nifty.index.searchsorted(_last, side="right")) - 1, len(nifty) - 1)
                if nifty_idx >= 63:
                    n_c = float(nifty['Close'].iloc[nifty_idx])
                    n5, n21, n63 = (float(nifty['Close'].iloc[nifty_idx - k]) for k in (5, 21, 63))
                    t5, t21, t63 = (float(df['Close'].iloc[idx - k]) for k in (5, 21, 63))
                    if min(n5, n21, n63, t5, t21, t63) > 0:
                        rs_1w = (current_price - t5) / t5 * 100 - (n_c - n5) / n5 * 100
                        rs_1m = (current_price - t21) / t21 * 100 - (n_c - n21) / n21 * 100
                        rs_3m_val = (current_price - t63) / t63 * 100 - (n_c - n63) / n63 * 100
                        comp_rs = (rs_1w * 0.10) + (rs_1m * 0.50) + (rs_3m_val * 0.40)

            base_data['comp_rs'] = round(float(comp_rs), 2) if np.isfinite(comp_rs) else np.nan
            base_data['rs_3m']   = round(float(rs_3m_val), 2) if np.isfinite(rs_3m_val) else np.nan
            base_data['rs_1w']   = round(float(rs_1w), 2) if np.isfinite(rs_1w) else np.nan
            base_data['rs_1m']   = round(float(rs_1m), 2) if np.isfinite(rs_1m) else np.nan

            # Volatility (Annualized)
            if len(df) > 60:
                daily_rets = df['Close'].pct_change().dropna()[-60:]
                vol_raw = daily_rets.std() * np.sqrt(252) * 100
                volatility = round(float(vol_raw), 1) if np.isfinite(vol_raw) else np.nan
            else:
                volatility = np.nan
            base_data['volatility'] = volatility

            # DNA Signal (OptComp-V22 Rules: Composite RS > 0, Price > 50MA, Vol > 1Cr)
            ma50_v = base_data.get('fiftyDayAverage')
            above_ma50 = bool(ma50_v is not None and np.isfinite(ma50_v) and ma50_v > 0 and current_price > ma50_v)
            vol_val = base_data.get('averageVolume', 0) * current_price

            if np.isfinite(comp_rs) and comp_rs > 0 and above_ma50 and vol_val > 10_000_000:
                base_data['dna_signal'] = 'BUY'
            elif np.isfinite(comp_rs) and comp_rs > 0 and above_ma50:
                base_data['dna_signal'] = 'WATCH'
            else:
                base_data['dna_signal'] = 'HOLD'

            # 7. Recommendation
            base_data['recommendation'] = _recommendation_for(scores.get('overall', 0))

            processed_rows.append(base_data)

        except Exception as e:
            _loop_errors[type(e).__name__ + ": " + str(e)[:120]] = _loop_errors.get(type(e).__name__ + ": " + str(e)[:120], 0) + 1
            continue
            
    # Roll the stored all-time-high bases forward -- only from the EOD engine
    # and only on a good-coverage run, so a bad Yahoo day never rewrites them.
    if update_ath and ath_rows and len(ath_updates) >= 0.5 * len(ath_rows):
        try:
            save_ath({**ath_rows, **ath_updates})
            print(f"[ENGINE] ATH table rolled forward for {len(ath_updates)}/{len(ath_rows)} tickers", flush=True)
        except Exception as e:
            print(f"[ENGINE] ATH table not saved: {e}", flush=True)

    # A per-ticker failure used to be swallowed silently; on 9 Nov 2026 one bug failed
    # 1,171 of 1,174 tickers and the log showed only "0% coverage".
    for _msg, _n in sorted(_loop_errors.items(), key=lambda kv: -kv[1])[:5]:
        print(f"[ENGINE] {_n} ticker(s) failed: {_msg}", flush=True)

    # Convert to DataFrame
    final_df = pd.DataFrame(processed_rows)
    # Stamp the snapshot with the session its prices are from. Files are named by the run's wall
    # clock, which is a different day on market holidays and after a late or failed run; loggers
    # that dated rows by the clock filed Monday 9 Nov's signals under the 10 Nov holiday.
    if len(final_df) and _last_bars:
        try:
            _bd = pd.Series([pd.Timestamp(x).tz_localize(None) if getattr(x, "tzinfo", None) is not None
                             else pd.Timestamp(x) for x in _last_bars]).dt.normalize()
            _bar_date = _bd.mode().iloc[0]
            if '_bar_date' in final_df.columns and len(final_df) >= 20:
                _fresh_mask = pd.to_datetime(final_df['_bar_date']) >= (_bar_date - pd.Timedelta(days=15))
                if not _fresh_mask.all():
                    _dropped = int((~_fresh_mask).sum())
                    print(f"[ENGINE] Dropping {_dropped} stale/delisted ticker(s) with last bar >15d before {_bar_date:%Y-%m-%d}", flush=True)
                    final_df = final_df[_fresh_mask].reset_index(drop=True)
            final_df = final_df.drop(columns=['_bar_date'], errors='ignore')
            final_df["bar_date"] = _bar_date.strftime("%Y-%m-%d")
            _nc = nifty["Close"][nifty.index.normalize() <= _bar_date] if not nifty.empty else pd.Series(dtype=float)
            if len(_nc) >= 2 and _nc.index[-1].normalize() == _bar_date:
                final_df["nifty_close"], final_df["nifty_prev_close"] = float(_nc.iloc[-1]), float(_nc.iloc[-2])
        except Exception as e:
            print(f"[ENGINE] bar_date stamp failed: {e}", flush=True)
    if '_bar_date' in final_df.columns:
        final_df = final_df.drop(columns=['_bar_date'], errors='ignore')
    coverage = len(final_df) / max(total_tickers, 1)
    # 🕵️ BOOBY TRAP: log how many tickers made it through
    print(f"[ENGINE] Processing complete: {len(processed_rows)}/{total_tickers} "
          f"tickers returned valid data ({coverage*100:.0f}% coverage).", flush=True)
    if not final_df.empty:
        print(f"[ENGINE] Output shape={final_df.shape}, key_cols={[c for c in ['ticker','currentPrice','dna_signal','comp_rs'] if c in final_df.columns]}", flush=True)
    else:
        print("[ENGINE] ⚠️  final_df is EMPTY — yfinance returned no usable data.", flush=True)

    # Coverage gate: even with retries in safe_download(), Yahoo can have a
    # genuinely bad day for the whole run. Writing a heavily degraded df as
    # today's parquet is exactly what produced the Jul-8 breadth/mood
    # zero-row corruption and the sector-rotation single-stock artifacts —
    # every downstream reader trusted "today's file exists" as "today's
    # file is good". Below this threshold, fall back to the most recent
    # prior day's parquet (known-good, just stale) instead of persisting
    # garbage, and skip the write entirely so tomorrow's file listing isn't
    # polluted with an empty/degraded entry for today's date.
    if not save:
        return final_df
    MIN_UNIVERSE_COVERAGE = 0.5
    if coverage < MIN_UNIVERSE_COVERAGE:
        print(f"[ENGINE] ⚠️  Coverage {coverage*100:.0f}% is below the "
              f"{MIN_UNIVERSE_COVERAGE*100:.0f}% safety threshold — today's fetch is "
              f"too degraded to trust. Falling back to the last good cached parquet "
              f"instead of writing this as today's data.", flush=True)
        return _fallback_parquet_or(final_df if not final_df.empty else fundamental_df)

    # Save to Parquet Cache for next time. Write to a temp file and rename
    # (atomic on POSIX) so a mid-write crash (OOM, CI timeout, disk full)
    # can never leave a truncated file at the real path for readers to trip
    # over — os.replace() only lands the fully-written file, or nothing.
    try:
        parquet_path = get_parquet_cache_path()
        tmp_path = f"{parquet_path}.tmp{os.getpid()}"
        final_df.to_parquet(tmp_path)
        os.replace(tmp_path, parquet_path)
    except Exception as e:
        print(f"[ENGINE] Parquet cache write failed: {e}", flush=True)
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    return final_df
