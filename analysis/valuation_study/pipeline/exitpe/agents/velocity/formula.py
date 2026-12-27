"""Frozen velocity add-on. Trained on velocity_train / engine_train only.
Feature: core_sue = surprise in the latest quarter's year-on-year change in core profit (pre-tax, ex other income/one-offs) versus the company's own previous four yearly changes.
Honest status: in training the multiple adjustment did not beat 'today's multiple kept'. The score is the part worth testing."""
from __future__ import annotations
import numpy as np,pandas as pd
B=0.05          # log points of multiple at full signal (hand-set and rounded, about half the fitted 0.07-0.12)
CAP=2.0         # core_sue is divided by this and clipped to -1..+1
MAX_H=1.0       # no evidence beyond one year: adjustment is 0 for longer horizons
def _get(df,c):
    c="v_"+c if "v_"+c in df.columns else c
    return pd.to_numeric(df[c],errors="coerce").to_numpy(float) if c in df.columns else np.full(len(df),np.nan)
def velocity_adj(df)->np.ndarray:
    """log adjustment to add to ln(exit multiple); 0 when the feature is missing or horizon > 1 year"""
    a=B*np.clip(_get(df,"core_sue")/CAP,-1,1); a=np.where(np.isfinite(a),a,0.0)
    return np.where(pd.to_numeric(df["h"],errors="coerce").to_numpy(float)<=MAX_H,a,0.0) if "h" in df.columns else a
def velocity_score(df)->np.ndarray:
    """rank within a date; higher = better expected price change over 6-12 months. NaN = no data (leave out). Ranks PRICE, not reported P/E."""
    return np.clip(_get(df,"core_sue"),-5,5)
