"""Cycle laboratory, frozen. No cycle rule beat keeping today's multiple out of sample, so the centre is the same for every row:
     fv_base = max(E_base * m0 + K, 1)
80% band = fv_base * exp(+/- 1.2816 * sd). Cycle groups use their own width by horizon; other rows use the cap-scaled widths of agents/multiple.
Constants come from training data only. Only the as-of columns in _ASOF are read; nothing is fitted here and no extra column is needed."""
from __future__ import annotations
import numpy as np, pandas as pd

Z80 = 1.2816
H = (0.5, 1.0, 2.0, 3.0)
SD_CYCLE = (0.33, 0.53, 0.79, 0.90)
SD_OTHER = (0.32, 0.52, 0.77, 0.82)
CAP_F = {"Large": 0.75, "Mid": 0.92, "Small": 1.21, "Micro": 1.21}
_NUM = ["h", "price", "m0", "m_base", "E0", "E_base", "K"]
_ASOF = _NUM + ["cap", "cyc"]


def predict(d):
    x = d.reindex(columns=_ASOF).copy()
    for c in _NUM: x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
    K = x["K"].fillna(0.0)
    m = x["m0"].where(x["m0"] > 0)
    m = m.fillna(((x["price"] - K) / x["E0"]).where(x["E0"] > 0).where(lambda s: s > 0)).fillna(x["m_base"])
    fv = (x["E_base"] * m + K).fillna(x["price"]).clip(lower=1.0)      # no usable earnings: price itself
    h = x["h"].fillna(1.0)
    other = np.interp(h, H, SD_OTHER) * x["cap"].astype(object).map(CAP_F).astype(float).fillna(1.0)
    sd = pd.Series(np.where(x["cyc"].notna(), np.interp(h, H, SD_CYCLE), other), index=x.index)
    w = np.exp(Z80 * sd)
    return pd.DataFrame({"fv_base": fv, "fv_lo": np.maximum(fv / w, 1.0), "fv_hi": fv * w}, index=x.index)
