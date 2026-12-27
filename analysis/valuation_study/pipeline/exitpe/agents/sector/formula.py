"""Frozen sector / earnings-state adjustment. Fitted on train only (dates to 2022-06). Expected effect on fair-value accuracy: about nil.
   ln(exit multiple) += A*(sec_r12_rank-0.5)*[mkt_b200>=B200_MIN] + B*clip(EPS yoy symmetric growth, -1, 1)"""
from __future__ import annotations
import numpy as np
import pandas as pd

A = 0.10          # top-ranked sector +5%, bottom-ranked sector -5%
B = 0.02          # EPS yoy at +1 or more: +2%; at -1 or less: -2%
B200_MIN = 0.28   # share of stocks above their 200-day average; below this the sector term is off (market washout)


def _col(df: pd.DataFrame, *names: str) -> np.ndarray:
    for n in names:
        if n in df.columns:
            return pd.to_numeric(df[n], errors="coerce").to_numpy(dtype=float)
    return np.full(len(df), np.nan)


def sector_adj(df: pd.DataFrame) -> np.ndarray:
    """Log adjustment to add to ln(exit multiple); 0 where any input is missing. Range about -0.07..+0.07."""
    rank, b200, eps = _col(df, "sec_r12_rank"), _col(df, "mkt_b200"), _col(df, "eps_yoy", "v_eps_yoy")
    out = A * (rank - 0.5) * (b200 >= B200_MIN) + B * np.clip(eps, -1, 1)
    return np.where(np.isfinite(rank) & np.isfinite(b200) & np.isfinite(eps), out, 0.0)


def sector_score(df: pd.DataFrame) -> np.ndarray:
    """Higher = better expected relative return. Same ordering as the adjustment."""
    return sector_adj(df)
