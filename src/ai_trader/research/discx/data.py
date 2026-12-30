"""DISCX data (frozen at the premise commit). Read-only.

FUTURES 1h (ES_F, NQ_F; data/raw/ext/<F>_1h.parquet, yfinance continuous front month, bars stamped at their open on the UTC
hour grid): partial bars (open + 1 h after the manifest's fetch time) dropped; TFSESSX's D-EXT1H-QA rules restated with the
tflong NYSE calendar (2000-2027) so the 2027 read can use them: the 17:00 ET bar and off-grid bars removed; a defect bar is
one opening 60 min after the previous bar whose open is more than 0.25 % from the previous close; every bar whose Globex
trade date (ET date of open + 6 h) is a quarterly expiry week (Mon-Fri of the third-Friday week of Mar / Jun / Sep / Dec:
roll splices), holds a defect bar, or is an NYSE early close is removed (fut_flags; equal to tfsessx.data.futures_flags on the
2024-2026 files, premise check). The futures price at ET time T is the close of the kept bar opening at T - 1 h (None when
that bar is missing or removed): F(16:00 ET) = close of the 15:00 ET bar, F(09:00 ET) = close of the 08:00 ET bar.

ETF rows (one NYSE trading day): 'ext1d' = data/raw/ext/<SYM>_1d.parquet raw official open / close (the registered gap;
TFLONG's D-ETFOPEN-QA: the raw daily open is the 09:30 open) with ex-dividend dates from the steps of ln(adj_close / close)
in the same file; 'ext1h' = the 09:30 ET bar's open and close (c1030) and the 15:30 ET bar's close of <SYM>_1h.parquet (days
whose last bar is not the 15:30 bar, 12:30 on early closes, are dropped). A row dated d whose close (16:00 ET, 13:00 ET on
early closes) is after the file's fetch time is partial and dropped.

Panel row (ETF day d, previous ETF row p): kind = tflong.data.classify(p, d) ('weekday' = Tuesday .. Friday after one
night, 'monday' = Friday -> Monday, 'post_holiday'); g = ln(open_d / close_p); oc = ln(close_d / open_d); f = ln(F(d 09:00 ET)
/ F(p 16:00 ET)) (NaN when either end is missing or removed by the QA: expiry weeks, defect dates, early closes on p or d);
n_win / n_exp = kept futures bars opening in [p 16:00 ET, d 09:00 ET) and the Globex hours expected there (17:00 ET halts and
the weekend closure out; a shortfall is a halt or a data hole); exdiv (d is an ex-dividend date of the ETF).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from . import common as C

DEFECT_GAP = 0.0025


# ============================================================================ manifest
def fetched_ms(key: str) -> int:
    """Fetch time (ms UTC) of a manifest entry (e.g. 'ES=F|1h')."""
    m = json.loads((C.EXT / "manifest.json").read_text(encoding="utf-8"))
    s = m[key]["fetched"]
    d = datetime.fromisoformat(s)
    d = d if d.tzinfo else d.replace(tzinfo=UTC)
    return int(d.timestamp() * 1000)


# ============================================================================ futures
def fut_raw(name: str) -> pl.DataFrame:
    """One ext futures 1h file: t (bar open, ms UTC), open / high / low / close; sorted, de-duplicated, partial bars dropped."""
    if name in C.EXCLUDED:
        raise ValueError(f"{name} is excluded")
    d = pl.read_parquet(C.EXT / f"{name}_1h.parquet")
    d = d.select(pl.col("ts").dt.epoch("ms").cast(pl.Int64).alias("t"), pl.col("open").cast(pl.Float64), pl.col("high").cast(pl.Float64),
                 pl.col("low").cast(pl.Float64), pl.col("close").cast(pl.Float64))
    d = d.sort("t").unique("t", keep="last").sort("t")
    return d.filter(pl.col("t") + C.H1 <= fetched_ms(C.MANIFEST_KEY[name]))


def expiry_weeks(years) -> frozenset:
    """ET dates Monday .. Friday of each quarterly (Mar / Jun / Sep / Dec) expiry week (tfsessx.common.expiry_weeks)."""
    from ai_trader.research.tfsessx import common as TS

    return TS.expiry_weeks(tuple(years))


def fut_flags(d: pl.DataFrame) -> dict[str, np.ndarray]:
    """D-EXT1H-QA flags per raw futures bar (TFSESSX's rules with the tflong 2000-2027 calendar; unit-tested)."""
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tfsessx import common as TS

    t = d["t"].to_numpy().astype(np.int64)
    o, c = d["open"].to_numpy(), d["close"].to_numpy()
    hr, mi, wd, ds = TS.ny_parts(t)
    td = TS.trade_date(t).astype(str)
    gap_prev = np.r_[np.inf, np.diff(t)]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.r_[np.nan, np.log(o[1:] / c[:-1])]
    defect = (gap_prev == C.H1) & (np.abs(g) > DEFECT_GAP)
    h17 = hr == 17
    offgrid = mi != 0
    defect_dates = set(td[defect])
    years = sorted({int(x[:4]) for x in td}) if len(td) else []
    expw = expiry_weeks(years) if years else frozenset()
    excl_date = np.array([(x in expw) or (x in defect_dates) or (x in TC.EARLY) for x in td], bool)
    remove = h17 | offgrid | excl_date
    return {"td": td, "defect": defect, "h17": h17, "offgrid": offgrid, "excl_date": excl_date, "remove": remove,
            "expiry": np.array([x in expw for x in td], bool), "early": np.array([x in TC.EARLY for x in td], bool),
            "defect_date": np.array([x in defect_dates for x in td], bool), "et_hour": hr, "et_min": mi, "wd": wd, "ds": ds.astype(str)}


def globex_open(t_open_ms) -> np.ndarray:
    """True for a 1h bar opening at t inside the Globex week (Sunday 18:00 ET .. Friday 17:00 ET, the daily 17:00-18:00 ET
    halt out). Exchange holiday schedules are not modelled (a shortfall in n_win on those nights is reported)."""
    from ai_trader.research.tfsessx import common as TS

    hr, mi, wd, _ = TS.ny_parts(np.asarray(t_open_ms, np.int64))
    hr, wd = hr.astype(int), wd.astype(int)
    return (hr != 17) & ~((wd == 5) & (hr >= 17)) & (wd != 6) & ~((wd == 7) & (hr < 18))


class FutClock:
    """Futures prices at ET clock times from the kept (QA-passed) bars: close of the bar opening at T - 1 h."""

    def __init__(self, d: pl.DataFrame, flags: dict | None = None):
        fl = fut_flags(d) if flags is None else flags
        keep = ~fl["remove"]
        self.t = d["t"].to_numpy().astype(np.int64)[keep]
        self.c = d["close"].to_numpy().astype(float)[keep]
        self.pos = {int(t): i for i, t in enumerate(self.t)}

    def at(self, when_ms: int) -> float | None:
        i = self.pos.get(int(when_ms) - C.H1)
        return None if i is None else float(self.c[i])

    def window(self, lo_ms: int, hi_ms: int) -> tuple[int, int]:
        """(kept bars opening in [lo, hi), Globex hours expected there)."""
        a, b = np.searchsorted(self.t, lo_ms), np.searchsorted(self.t, hi_ms)
        hours = np.arange(lo_ms, hi_ms, C.H1, dtype=np.int64)
        return int(b - a), int(globex_open(hours).sum()) if len(hours) else 0


# ============================================================================ ETF rows
def _close_hm(ds: str) -> tuple[int, int]:
    from ai_trader.research.tflong import common as TC

    return (13, 0) if ds in TC.EARLY else (16, 0)


def etf_1d(sym: str) -> pl.DataFrame:
    """ds, open, close, adj_close, exdiv for NYSE days of the ext raw 1d file (partial last row dropped)."""
    from ai_trader.research.tflong import common as TC

    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    d = pl.read_parquet(C.EXT / f"{sym}_1d.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("open").cast(pl.Float64),
                                                            pl.col("close").cast(pl.Float64), pl.col("adj_close").cast(pl.Float64))
    d = d.filter(pl.col("close").is_finite() & (pl.col("close") > 0) & pl.col("open").is_finite() & (pl.col("open") > 0))
    d = d.unique("ds", keep="last").sort("ds")
    d = d.filter(pl.Series([TC.nyse_day(x) for x in d["ds"].to_list()], dtype=pl.Boolean))
    fet = fetched_ms(C.MANIFEST_KEY[sym])
    d = d.filter(pl.Series([C.et_ms(x, *_close_hm(x)) <= fet for x in d["ds"].to_list()], dtype=pl.Boolean))
    lf = np.log(d["adj_close"].to_numpy() / d["close"].to_numpy())
    step = np.r_[0.0, np.diff(lf)]
    return d.with_columns(pl.Series("exdiv", np.abs(step) > 1e-4))


def etf_1h(sym: str) -> pl.DataFrame:
    """ds, open (09:30 bar open), c1030 (09:30 bar close), close (15:30 bar close; 12:30 on early closes) per NYSE day."""
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tfsessx import common as TS

    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    h = pl.read_parquet(C.EXT / f"{sym}_1h.parquet").select(pl.col("ts").dt.epoch("ms").cast(pl.Int64).alias("t"), pl.col("open").cast(pl.Float64),
                                                            pl.col("close").cast(pl.Float64)).sort("t").unique("t", keep="last").sort("t")
    h = h.filter(pl.col("t") + C.H1 <= fetched_ms(C.MANIFEST_KEY[f"{sym}_1h"]) + 30 * C.MIN)   # the 15:30 bar is 30 minutes
    hr, mi, _, ds = TS.ny_parts(h["t"].to_numpy())
    h = h.with_columns(pl.Series("ds", ds.astype(str)), pl.Series("hm", hr.astype(np.int32) * 60 + mi.astype(np.int32)))
    first = h.filter(pl.col("hm") == 9 * 60 + 30).select("ds", "open", pl.col("close").alias("c1030"))
    last = h.group_by("ds").agg(pl.col("close").sort_by("t").last(), pl.col("hm").max().alias("last_hm"))
    d = first.join(last, on="ds", how="inner").sort("ds")
    ok = [bool(r["last_hm"] == (12 * 60 + 30 if r["ds"] in TC.EARLY else 15 * 60 + 30)) and TC.nyse_day(r["ds"]) for r in d.iter_rows(named=True)]
    d = d.filter(pl.Series(ok, dtype=pl.Boolean)).select("ds", "open", "c1030", "close")
    return d.with_columns(pl.lit(False).alias("exdiv"))


def etf_rows(sym: str, src: str) -> pl.DataFrame:
    if src == "ext1d":
        return etf_1d(sym).with_columns(pl.lit(None, dtype=pl.Float64).alias("c1030"))
    if src == "ext1h":
        return etf_1h(sym)
    raise ValueError(src)


def panel(etf: str, fut: str, src: str = "ext1d", lo: str = "2024-08-01", hi: str = "2026-12-23", fut_d: pl.DataFrame | None = None,
          etf_d: pl.DataFrame | None = None) -> pl.DataFrame:
    """One row per ETF day d in [lo, hi) with a previous ETF row (see the module docstring)."""
    from ai_trader.research.tflong import data as TD

    e = etf_rows(etf, src) if etf_d is None else etf_d
    clk = FutClock(fut_raw(fut) if fut_d is None else fut_d)
    ds_all, o_all, c_all, ex_all = e["ds"].to_list(), e["open"].to_numpy(), e["close"].to_numpy(), e["exdiv"].to_list()
    c1030 = e["c1030"].to_numpy() if "c1030" in e.columns else np.full(len(ds_all), np.nan)
    rows = []
    for i in range(1, len(ds_all)):
        d, p = ds_all[i], ds_all[i - 1]
        if not (lo <= d < hi):
            continue
        t0, t1 = C.et_ms(p, *_close_hm(p)), C.et_ms(d, *C.FUT_TO)
        f0, f1 = clk.at(t0), clk.at(t1)
        nw, ne = clk.window(t0, t1)
        f = math.log(f1 / f0) if (f0 and f1 and f0 > 0 and f1 > 0) else float("nan")
        cv = c1030[i] if c1030[i] is not None else float("nan")
        r1030 = math.log(cv / c_all[i - 1]) if np.isfinite(cv) and cv > 0 else float("nan")
        rows.append({"etf": etf, "fut": fut, "src": src, "ds": d, "prev": p, "kind": TD.classify(p, d), "g": math.log(o_all[i] / c_all[i - 1]),
                     "oc": math.log(c_all[i] / o_all[i]), "r1030": r1030, "f": f, "t0": t0, "t1": t1, "n_win": nw, "n_exp": ne,
                     "exdiv": bool(ex_all[i]), "seg": C.seg_of(d), "week": "%04d-%02d" % date.fromisoformat(d).isocalendar()[:2]})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def usable(P: pl.DataFrame, kinds=("weekday",), exdiv: bool = False) -> pl.DataFrame:
    """Rows of the given kinds with finite g, oc, f (futures QA passed); ex-dividend days out unless exdiv."""
    if not P.height:
        return P
    m = pl.col("kind").is_in(list(kinds)) & pl.col("g").is_finite() & pl.col("f").is_finite() & pl.col("oc").is_finite()
    if not exdiv:
        m = m & ~pl.col("exdiv")
    return P.filter(m)


def seg_rows(P: pl.DataFrame, lo: str, hi: str) -> pl.DataFrame:
    return P.filter((pl.col("ds") >= lo) & (pl.col("ds") < hi)) if P.height else P


def pooled(kinds=("weekday",), src: str = "ext1d", exdiv: bool = False, pairs=C.PAIRS, lo: str = "2024-08-01", hi: str = "2026-12-23",
           fut_ds: dict | None = None, etf_ds: dict | None = None) -> pl.DataFrame:
    """The registered pooled rows (IVV on ES_F, QQQ on NQ_F) sorted by date then ETF."""
    out = []
    for etf, fut in pairs:
        P = panel(etf, fut, src, lo, hi, fut_d=(fut_ds or {}).get(fut), etf_d=(etf_ds or {}).get(etf))
        U = usable(P, kinds, exdiv)
        if U.height:
            out.append(U)
    return pl.concat(out).sort(["ds", "etf"]) if out else pl.DataFrame()


def day_index(ds: list[str]) -> tuple[np.ndarray, list[str]]:
    """Row -> day index (sorted unique dates)."""
    days = sorted(set(ds))
    pos = {d: i for i, d in enumerate(days)}
    return np.array([pos[d] for d in ds], np.int64), days


# ============================================================================ MEC-NQDISC-NVDA: trailing beta known before the morning
def oo_beta(etf_d: pl.DataFrame, fut_d: pl.DataFrame, n: int = C.BETA_N, n_min: int = C.BETA_MIN) -> dict[str, float]:
    """Per ETF row date d: OLS slope (with intercept) of the ETF's 09:30 open-to-open log returns on the futures' 09:00 ET
    'open'-to-'open' log returns over the n returns ending at the previous ETF row's open (known before d's morning; returns
    across a missing / QA-removed futures price are out; fewer than n_min usable -> no value)."""
    clk = FutClock(fut_d)
    ds = etf_d["ds"].to_list()
    o = etf_d["open"].to_numpy()
    F = np.array([clk.at(C.et_ms(x, *C.FUT_TO)) or np.nan for x in ds], float)
    re = np.r_[np.nan, np.log(o[1:] / o[:-1])]
    rf = np.r_[np.nan, np.log(F[1:] / F[:-1])]
    out = {}
    for i in range(1, len(ds)):
        lo = max(1, i - n)
        x, y = rf[lo:i], re[lo:i]          # returns k in [i - n, i - 1]: the last ends at row i - 1's open
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < n_min:
            continue
        xc, yc = x[m] - x[m].mean(), y[m] - y[m].mean()
        sxx = float(xc @ xc)
        if sxx > 0:
            out[ds[i]] = float(xc @ yc) / sxx
    return out


def nvda_rows(etf: str = "NVDA", fut: str = "NQ_F", kinds=("weekday",), lo: str = "2024-08-01", hi: str = "2026-12-23") -> pl.DataFrame:
    """Usable panel rows of a single stock / control on its index future with b_hat and g_res = g - b_hat f."""
    e = etf_1h(etf)
    fd = fut_raw(fut)
    U = usable(panel(etf, fut, "ext1h", lo, hi, fut_d=fd, etf_d=e), kinds)
    beta = oo_beta(e, fd)
    if not U.height:
        return U
    b = np.array([beta.get(d, np.nan) for d in U["ds"].to_list()], float)
    U = U.with_columns(pl.Series("b_hat", b)).filter(pl.col("b_hat").is_finite())
    return U.with_columns((pl.col("g") - pl.col("b_hat") * pl.col("f")).alias("g_res"))


# ============================================================================ pre-open (09:00-09:30 ET) futures moves (premise ceiling)
def fut_preopen(sym: str) -> pl.DataFrame:
    """tfallow.data.nq_preopen on <sym>_5m (futures only): ds, kind, x_f (previous close -> 09:00 ET), u_f (09:00 -> 09:30 ET)."""
    from ai_trader.research.tfallow import data as TA

    return TA.nq_preopen(sym)
