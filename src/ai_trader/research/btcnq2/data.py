"""BTCNQ2 data (frozen at the premise commit). Read-only.

DAILY (MEC-BTCNQ-TAILBETA). Closes of data/research/cotx/raw BTC_F, NQ_F (ES_F arm) through btceq.data.cotx_close (frozen).
Both are CME Globex trade-date bars (identical date sets since 2018, premise a). Common dates < 2026-12-22 (the 12-22 rows were
fetched intraday). Log returns on consecutive common rows; a return spanning more than 5 calendar days is dropped (data gap).
ROLL QA (the daily counterpart of TFSESSX's roll-week removal; yfinance keeps the expiring contract to its final settlement and
then switches): the return dated on the expiry row and the return of the next row are dropped for that future. Expiry rows:
NQ_F / ES_F the third Friday of Mar / Jun / Sep / Dec; BTC_F the last Friday of every month; when that Friday has no row, the
last row before it. z = return / sd (ddof 1) of the finite returns among the previous 60 rows of the same series (>= 50 finite
required): the ideation's 'trailing 60-day sd', on the common grid.

VIX (arm). data/raw/ext/IDX_VIX_1d close; state of trade date d = the previous VIX row's close against the terciles of the
252 VIX closes before it (point in time).

1h (OSA-NQVAR-TAG, TAILBETA's 1h arm). BTCEQ's frozen panel (btceq.data.panel: NQ_F 1h with TFSESSX's QA, BTCUSDT bn1h, each
z over its own trailing 30-day 1h sd, NYSE trade days with >= 3 cash and >= 3 Globex pairs) on SEGS1H.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from . import common as C


def closes(name: str) -> dict:
    from ai_trader.research.btceq import data as BD

    if name in C.EXCLUDED:
        raise ValueError(name)
    return BD.cotx_close(name)


def _third_fridays(years) -> list[str]:
    out = []
    for y in years:
        for m in (3, 6, 9, 12):
            fr = [date(y, m, d) for d in range(1, 29) if date(y, m, d).isoweekday() == 5]
            out.append(fr[2].isoformat())
    return out


def _last_fridays(years) -> list[str]:
    out = []
    for y in years:
        for m in range(1, 13):
            d = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
            while d.isoweekday() != 5:
                d -= timedelta(days=1)
            out.append(d.isoformat())
    return out


def expiry_rows(name: str, ds: list[str]) -> set[int]:
    """Row indices (into ds) of the expiry rows of future `name` (the Friday or the last row before it)."""
    years = range(int(ds[0][:4]), int(ds[-1][:4]) + 1)
    ex = _last_fridays(years) if name == C.BTCF else _third_fridays(years)
    arr = np.array(ds)
    out = set()
    for e in ex:
        k = int(np.searchsorted(arr, e, side="right")) - 1
        if 0 <= k < len(ds) and (date.fromisoformat(e) - date.fromisoformat(ds[k])).days <= 4:
            out.add(k)
    return out


def zscore(r: np.ndarray, n: int = C.SD_N, nmin: int = C.SD_MIN) -> np.ndarray:
    """r / sd of the finite values among the previous n rows (>= nmin finite); works on 1-D or 2-D (rows = worlds) arrays."""
    r = np.asarray(r, float)
    one = r.ndim == 1
    R = r[None, :] if one else r
    f = np.isfinite(R)
    v = np.where(f, R, 0.0)
    c0 = np.concatenate([np.zeros((R.shape[0], 1)), np.cumsum(f, 1)], 1)
    c1 = np.concatenate([np.zeros((R.shape[0], 1)), np.cumsum(v, 1)], 1)
    c2 = np.concatenate([np.zeros((R.shape[0], 1)), np.cumsum(v * v, 1)], 1)
    T = R.shape[1]
    i = np.arange(T)
    lo = np.maximum(i - n, 0)
    cnt = c0[:, i] - c0[:, lo]
    s1 = c1[:, i] - c1[:, lo]
    s2 = c2[:, i] - c2[:, lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = np.sqrt(np.maximum(s2 - s1 * s1 / cnt, 0.0) / (cnt - 1))
        z = np.where((cnt >= nmin) & (i >= n) & (sd > 0), R / sd, np.nan)
    z[~f] = np.nan
    sd = np.where((cnt >= nmin) & (i >= n), sd, np.nan)
    return (z[0], sd[0]) if one else (z, sd)


def daily(a: str = C.BTCF, b: str = C.NQF, qa: bool = True, end: str = C.HO[1]) -> dict:
    """Common-date daily panel of futures a (y side) and b (x side): ds, ra, rb, za, zb, sa, sb, roll flags, QA counts."""
    ca, cb = closes(a), closes(b)
    ds = sorted(d for d in set(ca) & set(cb) if d < end)
    pa, pb = np.log([ca[d] for d in ds]), np.log([cb[d] for d in ds])
    ra, rb = np.r_[np.nan, np.diff(pa)], np.r_[np.nan, np.diff(pb)]
    od = np.array([date.fromisoformat(d).toordinal() for d in ds])
    gap = np.r_[0, np.diff(od)]
    big = gap > 5
    ra[big] = np.nan
    rb[big] = np.nan
    qa_n = {"rows": len(ds), "gap_gt5": int(big.sum())}
    roll_a = np.zeros(len(ds), bool)
    roll_b = np.zeros(len(ds), bool)
    if qa:
        for k in expiry_rows(a, ds):
            roll_a[k] = True
            if k + 1 < len(ds):
                roll_a[k + 1] = True
        for k in expiry_rows(b, ds):
            roll_b[k] = True
            if k + 1 < len(ds):
                roll_b[k + 1] = True
        ra[roll_a] = np.nan
        rb[roll_b] = np.nan
    qa_n |= {"roll_rows_a": int(roll_a.sum()), "roll_rows_b": int(roll_b.sum())}
    za, sa = zscore(ra)
    zb, sb = zscore(rb)
    return {"ds": np.array(ds), "od": od, "ra": ra, "rb": rb, "za": za, "zb": zb, "sa": sa, "sb": sb, "roll_a": roll_a, "roll_b": roll_b,
            "qa": qa_n, "a": a, "b": b}


def seg_mask(D: dict, lo: str, hi: str) -> np.ndarray:
    return (D["ds"] >= lo) & (D["ds"] < hi) & np.isfinite(D["za"]) & np.isfinite(D["zb"])


def vix_state(ds: np.ndarray) -> np.ndarray:
    """'hi' / 'lo' / 'mid' / '' per trade date from the previous VIX close against its trailing 252-close terciles."""
    v = pl.read_parquet(C.ROOT / "data" / "raw" / "ext" / "IDX_VIX_1d.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("d"), "close")
    v = v.filter(pl.col("close").is_finite()).unique("d", keep="last").sort("d")
    vd, vc = np.array(v["d"].to_list()), v["close"].to_numpy()
    out = np.full(len(ds), "", dtype=object)
    for i, d in enumerate(ds):
        k = int(np.searchsorted(vd, d)) - 1           # previous VIX row (strictly before d)
        if k < 252:
            continue
        w = vc[k - 252:k]
        lo, hi = np.quantile(w, [1 / 3, 2 / 3])
        out[i] = "hi" if vc[k] > hi else ("lo" if vc[k] < lo else "mid")
    return out


# ============================================================================ 1h
def panel1h(fs: dict | None = None, cs: dict | None = None) -> dict:
    from ai_trader.research.btceq import data as BD

    return BD.panel(C.NQF, "BTCUSDT", fs=fs, cs=cs, segs=C.SEGS1H)


def nq_forecast(fs: dict) -> dict:
    """Point-in-time NQ 1h variance forecast per kept NQ bar with a return: hour-of-week factor x trailing mean r^2 x
    exp(log-HAR prediction of the deseasonalised squared return), HAR refitted by OLS at each trade date on all earlier rows.
    Returns {t: forecast} arrays (NaN where the factor or the fit is not yet available)."""
    from ai_trader.research.btceq import data as BD
    from ai_trader.research.tfsessx import common as TS

    m = np.isfinite(fs["r"])
    t, r, td = fs["t"][m], fs["r"][m], fs["td"][m]
    hr, _, wd, _ = TS.ny_parts(t)
    slot = (np.asarray(wd, int) % 7) * 24 + np.asarray(hr, int)
    r2 = r * r
    days = sorted(set(td.tolist()))
    u = np.full(len(t), np.nan)
    scale = np.full(len(t), np.nan)
    t_first = int(t[0])
    for D in days:
        t0 = BD._t0_ms(D)
        if t0 - t_first < C.FAC_MIN_DAYS * C.DAY:
            continue
        a, b = np.searchsorted(t, t0 - C.FAC_DAYS * C.DAY), np.searchsorted(t, t0)
        if b - a < 200:
            continue
        mall = float(r2[a:b].mean())
        cnt = np.bincount(slot[a:b], minlength=168)
        sm = np.bincount(slot[a:b], weights=r2[a:b], minlength=168)
        fac = np.where(cnt >= 3, sm / np.maximum(cnt, 1) / mall, 1.0)
        fac = np.where(fac > 0, fac, 1.0)
        idx = np.nonzero(td == D)[0]
        scale[idx] = fac[slot[idx]] * mall
        u[idx] = r2[idx] / scale[idx]
    # HAR features from u up to k - 1
    lu = np.log(u + C.HAR_EPS)
    feats = []
    uf = np.where(np.isfinite(u), u, np.nan)
    for L in C.HAR_LAGS:
        s = np.full(len(u), np.nan)
        cs = np.r_[0.0, np.cumsum(np.nan_to_num(uf))]
        cn = np.r_[0, np.cumsum(np.isfinite(uf))]
        k = np.arange(len(u))
        lo = np.maximum(k - L, 0)
        n = cn[k] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where((n == L) & (k >= L), (cs[k] - cs[lo]) / n, np.nan)
        feats.append(np.log(s + C.HAR_EPS))
    X = np.column_stack([np.ones(len(u))] + feats)
    ok = np.isfinite(X).all(1) & np.isfinite(lu)
    fc = np.full(len(t), np.nan)
    XtX = np.zeros((4, 4))
    Xty = np.zeros(4)
    nfit = 0
    for D in days:
        idx = np.nonzero(td == D)[0]
        if nfit >= C.HAR_MIN:
            beta = np.linalg.solve(XtX + 1e-9 * np.eye(4), Xty)
            g = idx[np.isfinite(X[idx]).all(1) & np.isfinite(scale[idx])]
            fc[g] = scale[g] * np.exp(X[g] @ beta)
        g2 = idx[ok[idx]]
        XtX += X[g2].T @ X[g2]
        Xty += X[g2].T @ lu[g2]
        nfit += len(g2)
    return {"t": t, "fc": fc, "slot": slot, "td": td}


def tag_b(P: dict, F: dict) -> dict:
    """Tag B on panel hours: forecast >= the (1 - rho) quantile of the forecasts of the previous THR_DAYS panel trade days,
    rho = the share of cash hours among those same panel hours (A's flag rate, point in time). NaN-able: 'avail' mask."""
    pos = {int(x): i for i, x in enumerate(F["t"])}
    v = np.array([F["fc"][pos[int(x)]] if int(x) in pos else np.nan for x in P["t"]])
    days = sorted(set(P["td"].tolist()))
    di = {d: i for i, d in enumerate(days)}
    dix = np.array([di[d] for d in P["td"]])
    cash = P["session"] == "cash"
    flag = np.zeros(len(v), bool)
    avail = np.zeros(len(v), bool)
    thr = np.full(len(days), np.nan)
    rho = np.full(len(days), np.nan)
    for j, d in enumerate(days):
        if j < C.THR_DAYS:
            continue
        w = (dix >= j - C.THR_DAYS) & (dix < j) & np.isfinite(v)
        if w.sum() < C.THR_MIN:
            continue
        rho[j] = float(cash[w].mean())
        thr[j] = float(np.quantile(v[w], 1.0 - rho[j]))
        cur = (dix == j) & np.isfinite(v)
        avail[cur] = True
        flag[cur] = v[cur] >= thr[j]
    return {"v": v, "flag": flag, "avail": avail, "rho_by_day": rho, "days": days}
