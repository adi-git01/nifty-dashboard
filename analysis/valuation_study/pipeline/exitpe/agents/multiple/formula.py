"""Exit multiple, frozen. All constants were set on training data only (start dates 2017-09..2021-09, ends <= 2022-09).
PRIMARY variant to be tested: exit_multiple()  = keep today's multiple (no fitted centre), cap-scaled 80% band.
  simple()  same centre, one band width per horizon.
  rich()    today's multiple, handing back half of the forecast growth: m0 * (E0/E_base)^0.5.
Fair value = max(E_s*mult_s + K, 1).  80% interval = FV_base * exp(+/-1.2816*sd).
mult_bear/mult_bull are solved on the engine's own bear/bull earnings so that E_s*mult_s+K lands on the ends of that
interval, then limited to mult_bear <= mult_base <= mult_bull. Only as-of columns are read; nothing is fitted here."""
from __future__ import annotations
import numpy as np, pandas as pd

Z80 = 1.2816
H = (0.5, 1.0, 2.0, 3.0)
SD_KEEP = (0.32, 0.52, 0.77, 0.82)      # keep-today's-multiple centre
SD_RICH = (0.32, 0.50, 0.75, 0.75)      # half give-back centre
CAP_F = {"Large": 0.75, "Mid": 0.92, "Small": 1.21, "Micro": 1.21}   # Micro set equal to Small by judgement
GIVE_BACK = 0.5                         # share of forecast growth handed back through a lower multiple (rich only)
_ASOF = ["h", "price", "cap", "m_base", "m0", "E0", "E_bear", "E_base", "E_bull", "K"]


def _today(d):
    m = d["m0"].where(d["m0"] > 0)
    m = m.fillna(((d["price"] - d["K"]) / d["E0"]).where(d["E0"] > 0).where(lambda s: s > 0))
    return m.fillna(d["m_base"])        # last resort: engine's own multiple


def _pack(d, base, sd):
    K = d["K"].fillna(0.0)
    fv = np.maximum(d["E_base"] * base + K, 1.0)
    out = pd.DataFrame({"mult_base": base}, index=d.index)
    for s, sg in (("bear", -1), ("bull", 1)):
        E = d["E_" + s].where(d["E_" + s] > 0).fillna(d["E_base"])
        m = (fv * np.exp(sg * Z80 * sd) - K) / E
        out["mult_" + s] = np.minimum(m.clip(lower=0.01), base) if sg < 0 else np.maximum(m, base)
    out["sd"] = sd
    return out[["mult_base", "mult_bear", "mult_bull", "sd"]]


def _prep(df):
    d = df.reindex(columns=_ASOF).copy()          # outcome columns can never get in
    for c in _ASOF:
        if c != "cap": d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def _sd(d, table, cap):
    s = pd.Series(np.interp(d["h"], H, table), index=d.index)
    return s * d["cap"].map(CAP_F).astype(float).fillna(1.0) if cap else s


def simple(df):
    d = _prep(df); return _pack(d, _today(d), _sd(d, SD_KEEP, False))


def rich(df):
    d = _prep(df)
    g = np.log((d["E_base"] / d["E0"]).where((d["E_base"] > 0) & (d["E0"] > 0))).fillna(0.0)
    return _pack(d, _today(d) * np.exp(-GIVE_BACK * g), _sd(d, SD_RICH, True))


def exit_multiple(df):
    """PRIMARY."""
    d = _prep(df); return _pack(d, _today(d), _sd(d, SD_KEEP, True))
