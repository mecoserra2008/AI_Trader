"""VIXTIE data (frozen at the premise commit). Read-only.

DAILY CLOCK (MEC-VIXTIE-ALT). Rows = CME trade dates of cotx/raw NQ_F (ES_F arm) before 2026-12-22 on which ETHUSDT's bn1h
bar opening 15:00 ET exists (vovrep.data.bn_bars, filler runs screened). The crypto close of trade date d = the close of the
bn1h bar opening 15:00 ET on ET date d, i.e. 16:00 ET, the hour whose close matches NQ_F's daily close best (premise a). Log
returns on consecutive rows; a return spanning > 5 calendar days is dropped. NQ_F roll QA as BTCNQ2 (the return on the expiry
row, the third Friday of Mar / Jun / Sep / Dec or the last row before it, and on the next row dropped); the crypto legs have no
roll. Basket = mean of the five alts' log returns (all five finite). z = return / sd of the finite returns among the previous
60 rows (>= 50): btcnq2.data.zscore (frozen).

VIX STATE (point in time). state_before(ref) = the last VIX row dated strictly before ref against the terciles of the `win`
VIX closes before that row: 'hi' above the upper tercile, 'lo' below the lower one, 'mid' otherwise, '' without history.
Registered daily state: ref = the previous panel row's date (the day whose 16:00 ET close opens the return window), so the
VIX close used (16:15 ET of an earlier day) is known at least about 24 h before the window opens. The ideation's prior-day
close (ref = d; VIX closes 16:15 ET, 15 minutes after the window opened; BTCNQ2's arm convention) is an arm. Hourly state:
ref = the Globex trade date (the previous day's 16:15 ET close precedes the 18:00 ET session start).

1h (MEC-VIXTIE-BTC1H). BTCEQ's frozen panel (btceq.data.panel: NQ_F 1h with TFSESSX's QA, BTCUSDT bn1h, each z over its own
trailing 30-day 1h sd, NYSE trade days with >= 3 cash and >= 3 Globex pairs) on SEGS1H.

TRIG (OSA-VIXTIE-TRIG). btcnq2.data.daily(BTC_F, NQ_F) with its roll QA (frozen).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from . import common as C


# ============================================================================ VIX family
def vix(name: str = "IDX_VIX_1d") -> tuple[np.ndarray, np.ndarray]:
    v = pl.read_parquet(C.ROOT / "data" / "raw" / "ext" / f"{name}.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("d"), "close")
    v = v.filter(pl.col("close").is_finite() & (pl.col("close") > 0)).unique("d", keep="last").sort("d")
    return np.array(v["d"].to_list()), v["close"].to_numpy().astype(float)


def tercile_state(vd: np.ndarray, vc: np.ndarray, ref, win: int = C.VIX_WIN) -> np.ndarray:
    """'hi' / 'lo' / 'mid' / '' per ref date: the last row strictly before ref against the terciles of the win rows before it."""
    ref = np.asarray(ref, dtype=object)
    out = np.full(len(ref), "", dtype=object)
    for i, d in enumerate(ref):
        if not d:
            continue
        k = int(np.searchsorted(vd, d)) - 1
        if k < win:
            continue
        w = vc[k - win:k]
        lo, hi = np.quantile(w, [1 / 3, 2 / 3])
        out[i] = "hi" if vc[k] > hi else ("lo" if vc[k] < lo else "mid")
    return out


def last_before(vd: np.ndarray, vc: np.ndarray, ref) -> np.ndarray:
    """Value of the last row strictly before each ref date (NaN without one)."""
    ref = np.asarray(ref, dtype=object)
    out = np.full(len(ref), np.nan)
    for i, d in enumerate(ref):
        if not d:
            continue
        k = int(np.searchsorted(vd, d)) - 1
        if k >= 0:
            out[i] = vc[k]
    return out


def prev_ref(ds: np.ndarray) -> np.ndarray:
    """The previous panel row's date per row ('' for the first)."""
    return np.r_[np.array([""], dtype=object), np.asarray(ds, dtype=object)[:-1]]


def daily_state(ds: np.ndarray, win: int = C.VIX_WIN, prior_day: bool = False, name: str = "IDX_VIX_1d") -> np.ndarray:
    vd, vc = vix(name)
    return tercile_state(vd, vc, np.asarray(ds, dtype=object) if prior_day else prev_ref(ds), win)


# ============================================================================ crypto closes at the CME clock
def clock_closes(sym: str) -> tuple[dict, dict]:
    """{ET date: close of the bn1h bar opening CLOCK_OPEN_ET:00 ET} and coverage info."""
    from ai_trader.research.tfsessx import common as TS
    from ai_trader.research.vovrep import data as VD

    if sym in C.EXCLUDED:
        raise ValueError(sym)
    raw, info = VD.bn_bars(sym, screen=True)
    t = raw["ts"].to_numpy().astype(np.int64)
    c = raw["close"].to_numpy().astype(float)
    hr, mi, _, ds = TS.ny_parts(t)
    m = (np.asarray(hr) == C.CLOCK_OPEN_ET) & (np.asarray(mi) == 0)
    out = dict(zip(np.asarray(ds)[m].tolist(), c[m].tolist(), strict=True))
    info = dict(info) | {"clock_rows": int(m.sum()), "first": min(out) if out else None, "last": max(out) if out else None}
    return out, info


def _ret(px: np.ndarray, big: np.ndarray) -> np.ndarray:
    r = np.r_[np.nan, np.diff(np.log(px))]
    r[big] = np.nan
    return r


def daily_alt(fut: str = C.NQF, end: str = C.HO[1], closes: dict | None = None) -> dict:
    """Panel on NQ (or ES) trade dates with an ETH clock close: x = futures z (roll QA), ys = {ETH, BASKET, BTC} (r, z, sd)."""
    from ai_trader.research.btceq import data as BD
    from ai_trader.research.btcnq2 import data as N2

    cl = closes if closes is not None else {s: clock_closes(s)[0] for s in (C.ETH, *C.ALTS, C.BTC)}
    cf = BD.cotx_close(fut)
    ds = sorted(d for d in cf if d < end and d in cl[C.ETH])
    od = np.array([date.fromisoformat(d).toordinal() for d in ds])
    big = np.r_[False, np.diff(od) > 5]
    rb = _ret(np.array([cf[d] for d in ds]), big)
    roll = np.zeros(len(ds), bool)
    for k in N2.expiry_rows(fut, ds):
        roll[k] = True
        if k + 1 < len(ds):
            roll[k + 1] = True
    rb[roll] = np.nan
    ys = {}
    rets = {}
    for s in (C.ETH, *C.ALTS, C.BTC):
        px = np.array([cl[s].get(d, np.nan) for d in ds])
        rets[s] = _ret(px, big)
    rets["BASKET"] = np.mean(np.vstack([rets[s] for s in C.ALTS]), 0)          # NaN unless all five are finite
    for key, s in (("ETH", C.ETH), ("BASKET", "BASKET"), ("BTC", C.BTC)):
        z, sd = N2.zscore(rets[s])
        ys[key] = {"r": rets[s], "z": z, "sd": sd}
    zb, sb = N2.zscore(rb)
    return {"ds": np.array(ds), "od": od, "rb": rb, "zb": zb, "sb": sb, "ys": ys, "roll_rows": int(roll.sum()), "gap_gt5": int(big.sum()),
            "fut": fut}


def view(D: dict, key: str) -> dict:
    """btcnq2-style dict (y side 'a', x side 'b') for one crypto series of a daily_alt panel."""
    y = D["ys"][key]
    return {"ds": D["ds"], "od": D["od"], "ra": y["r"], "za": y["z"], "sa": y["sd"], "rb": D["rb"], "zb": D["zb"], "sb": D["sb"]}


def raw_view(D: dict, key: str) -> dict:
    """The registered raw-slope view: log returns on the rows where both z's are defined (same sample as the z view)."""
    y = D["ys"][key]
    ok = np.isfinite(y["z"]) & np.isfinite(D["zb"])
    return {"ds": D["ds"], "od": D["od"], "ra": np.where(ok, y["r"], np.nan), "rb": np.where(ok, D["rb"], np.nan), "sa": y["sd"], "sb": D["sb"],
            "za": y["z"], "zb": D["zb"]}


def seg_mask(D: dict, lo: str, hi: str, key: str = "ETH") -> np.ndarray:
    return (D["ds"] >= lo) & (D["ds"] < hi) & np.isfinite(D["ys"][key]["z"]) & np.isfinite(D["zb"])


# ============================================================================ 1h
def panel1h(fs: dict | None = None, cs: dict | None = None, segs: dict | None = None) -> dict:
    from ai_trader.research.btceq import data as BD

    return BD.panel(C.NQF, C.BTC, fs=fs, cs=cs, segs=segs or C.SEGS1H)


def add_raw_1h(P: dict, fs: dict, cs: dict) -> dict:
    """Raw 1h log returns (xr futures, yr BTC) for the panel's hours (the registered raw-slope statistic)."""
    fpos = {int(t): i for i, t in enumerate(fs["t"])}
    cpos = {int(t): i for i, t in enumerate(cs["t"])}
    P = dict(P)
    P["xr"] = np.array([fs["r"][fpos[int(t)]] for t in P["t"]])
    P["yr"] = np.array([cs["r"][cpos[int(t)]] for t in P["t"]])
    return P


def hourly_state(td: np.ndarray, win: int = C.VIX_WIN) -> np.ndarray:
    vd, vc = vix()
    u = sorted(set(np.asarray(td).tolist()))
    st = dict(zip(u, tercile_state(vd, vc, np.array(u, dtype=object), win).tolist(), strict=True))
    return np.array([st[x] for x in td], dtype=object)


# ============================================================================ TRIG
def trig_panel(end: str = C.HO[1]) -> dict:
    from ai_trader.research.btcnq2 import data as N2

    return N2.daily(C.BTCF, C.NQF, qa=True, end=end)


def log_rv(rb: np.ndarray, n: int = C.RV_N, nmin: int = C.RV_MIN) -> np.ndarray:
    """log of the mean squared finite return over rows s - n + 1 .. s (>= nmin finite), known at row s's close."""
    f = np.isfinite(rb)
    v = np.where(f, rb * rb, 0.0)
    c0 = np.r_[0, np.cumsum(f)]
    c1 = np.r_[0.0, np.cumsum(v)]
    i = np.arange(len(rb)) + 1
    lo = np.maximum(i - n, 0)
    cnt = c0[i] - c0[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((cnt >= nmin) & (i >= n), np.log((c1[i] - c1[lo]) / cnt), np.nan)
    return out


def monthly_origins(ds: np.ndarray, start: str = C.TRIG_FROM) -> np.ndarray:
    """Index of the first row of each calendar month from start."""
    out, seen = [], set()
    for i, d in enumerate(ds):
        if d >= start and d[:7] not in seen:
            seen.add(d[:7])
            out.append(i)
    return np.array(out, int)
