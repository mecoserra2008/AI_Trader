"""V1CH futures selection haircut (D-V1CH-3, registered 7653dfc): walk-forward choice among the TRENDSR variants.

WF-13 / WF-9: at each 1 Jan Y (2006 .. 2026) the variant with the highest expanding daily Sharpe (sqrt 252, trading-day
rows 2005-01-04 .. 31 Dec Y-1) is used for year Y; 2005 uses V0 (the replicated base, the a-priori design). The stream is
put on calendar days, 0-filled inside its span, like the BOOKX TRENDSR|FUT|V11_trendonly column.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from ai_trader.research.v1ch import common as V

SRC = V.ROOT / "data" / "research" / "trendsr" / "daily_futures.parquet"
VARS13 = ("V0", "V1_lb0.5", "V2_lb1.5", "V3_cost1.5", "V4_cost2", "V5_theircost", "V6_nextclose", "V7_Fonly", "V8_rollraw",
          "V9_rollcotx", "V10_nogates", "V11_trendonly", "V12_nocarry")
VARS9 = tuple(v for v in VARS13 if v not in ("V3_cost1.5", "V4_cost2", "V5_theircost", "V6_nextclose"))
T0 = pd.Timestamp("2005-01-04")
IS_END_FUT = pd.Timestamp("2026-06-30")
GAMMA = 0.5772156649


def load() -> pd.DataFrame:
    return pd.read_parquet(SRC).loc[T0:, list(VARS13)]


def sharpe252(x: pd.Series) -> float:
    x = x.dropna()
    s = x.std(ddof=1)
    return float(x.mean() / s * math.sqrt(252)) if len(x) > 20 and s > 0 else float("nan")


def wf_choice(D: pd.DataFrame, cands, y0: int = 2006, y1: int = 2026) -> dict[int, str]:
    out = {2005: "V0"}
    for y in range(y0, y1 + 1):
        past = D.loc[:pd.Timestamp(f"{y - 1}-12-31"), list(cands)]
        srs = {c: sharpe252(past[c]) for c in cands}
        out[y] = max(srs, key=lambda c: (np.nan_to_num(srs[c], nan=-9e9), -list(cands).index(c)))
    return out


def wf_stream(D: pd.DataFrame, choice: dict[int, str]) -> pd.Series:
    parts = [D.loc[(D.index.year == y), c] for y, c in sorted(choice.items())]
    return pd.concat(parts).sort_index()


def to_calendar(x: pd.Series, end: pd.Timestamp | None = None) -> pd.Series:
    """Trading-day stream -> calendar days, 0-filled inside its span (the BOOKX FUT convention)."""
    x = x.dropna()
    idx = pd.date_range(x.index[0], end or x.index[-1], freq="D")
    return x.reindex(idx).fillna(0.0)


def sr0(var_sr_ann: float, n: int) -> float:
    """Expected maximum Sharpe of n equally good trials (Bailey / Lopez de Prado), annual units."""
    return float(math.sqrt(max(var_sr_ann, 0.0)) * ((1 - GAMMA) * norm.ppf(1 - 1.0 / n) + GAMMA * norm.ppf(1 - 1.0 / (n * math.e))))


def dsr_shift(x: pd.Series, haircut: float, lo=T0, hi=IS_END_FUT) -> pd.Series:
    """x minus a constant so that its Sharpe over [lo, hi] (trading-day rows, sqrt 252) falls by `haircut`."""
    sd = x.loc[lo:hi].dropna().std(ddof=1)
    return x - haircut * sd / math.sqrt(252)


def run(end: pd.Timestamp) -> dict:
    D = load()
    is_srs = {c: sharpe252(D.loc[:IS_END_FUT, c]) for c in VARS13}
    var13 = float(np.var(list(is_srs.values()), ddof=1))
    h13 = sr0(var13, 13)
    c13, c9 = wf_choice(D, VARS13), wf_choice(D, VARS9)
    wf13, wf9 = wf_stream(D, c13), wf_stream(D, c9)
    dsr_v11 = dsr_shift(D["V11_trendonly"], h13)
    streams = {"V11": to_calendar(D["V11_trendonly"]), "WF13": to_calendar(wf13), "WF9": to_calendar(wf9),
               "DSR13": to_calendar(dsr_v11)}
    n_obs = int(D.loc[:IS_END_FUT, "V11_trendonly"].notna().sum())
    sr_v11 = is_srs["V11_trendonly"]

    def dsr(sr_ann, var_ann, n):
        s = sr_ann / math.sqrt(252)
        s0 = sr0(var_ann, n) / math.sqrt(252)
        return float(norm.cdf((s - s0) * math.sqrt(n_obs - 1)))

    seg = {}
    for nm, s in (("V11", D["V11_trendonly"]), ("WF13", wf13), ("WF9", wf9), ("DSR13", dsr_v11)):
        seg[nm] = {"2006_2026H1": sharpe252(s.loc["2006-01-01":IS_END_FUT]), "IS_2022_2026H1": sharpe252(s.loc[V.IS0:IS_END_FUT]),
                   "2021_2026H1": sharpe252(s.loc["2021-01-01":IS_END_FUT]), "HO": sharpe252(s.loc[V.CUT:end])}
    info = {"variant_IS_sharpe_2005_2026H1": is_srs, "var_sr_13": var13, "SR0_13": h13, "choice_WF13": {str(k): v for k, v in c13.items()},
            "choice_WF9": {str(k): v for k, v in c9.items()}, "segments": seg,
            "share_years_V11_WF13": float(np.mean([v == "V11_trendonly" for k, v in c13.items() if k >= 2006])),
            "DSR_V11_N13": dsr(sr_v11, var13, 13), "n_obs": n_obs}
    return {"info": info, "streams": streams}
