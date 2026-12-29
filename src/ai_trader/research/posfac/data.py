"""POSFAC data (block POS): the five positioning inputs and the factor at every 8h origin of the FUNDR panel (BTC, ETH), and
the Binance 24h taker-buy imbalance for the L20 coins. Every input at origin t uses rows with known_ts <= t.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name posfac -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.posfac.data        # -> scratchpad/posfac/out/{factor_<SYM>,ti}.parquet

Inputs (read only): FUNDR feat (data/research/fundr/feat/<SYM>.parquet: f24, ls), lake alt_series deribit perp_funding_8h and
deribit_svi iv_rr25_30, lake alt_series fred TB3MS, XFUND cme_obs_{BTC,ETH}.parquet, casclong bn1h. Nothing is written to the lake.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.posfac import common as C

FUNDR_FEAT = C.ROOT / "data" / "research" / "fundr" / "feat"
XFUND = C.ROOT / "data" / "research" / "xfund"
BN1H = C.ROOT / "data" / "research" / "casclong" / "bn1h"
AS_OF = datetime(2026, 12, 29, 6, tzinfo=UTC)
COIN = {"BTCUSDT": "BTC", "ETHUSDT": "ETH"}
INPUTS = ("x1_bybit", "x2_deribit", "x3_cme", "x4_rr25", "x5_ls")
CME_LAG_MS = 12 * C.H
CME_STALE_MS = 4 * C.DAY
RR_STALE_MS = 3 * C.DAY
DER_STALE_MS = C.DAY


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def _lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '300MB'")
    lk.con.execute("SET threads = 1")
    return lk


def tbill_month_rule(day: date, monthly: dict[tuple[int, int], float]) -> float:
    """TB3MS (decimal) usable on `day`: month m is known from the 5th of month m + 1 (release lag); the latest such month."""
    y, m = day.year, day.month
    k = 1 if day.day >= 5 else 2
    mm = m - k
    yy = y
    while mm <= 0:
        mm += 12
        yy -= 1
    for _ in range(24):
        if (yy, mm) in monthly:
            return monthly[(yy, mm)]
        mm -= 1
        if mm == 0:
            mm, yy = 12, yy - 1
    return float("nan")


def tbill_monthly(lk) -> dict[tuple[int, int], float]:
    f = lk.read_asof("alt_series", AS_OF, filters={"source": "fred", "series_id": "TB3MS"})
    f = f.select(pl.col("event_ts").dt.date().alias("d"), pl.col("value").cast(pl.Float64)).sort("d")
    return {(r[0].year, r[0].month): r[1] / 100 for r in f.iter_rows()}


def cme_inputs(coin: str, monthly: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(known ms, event ms, basis over T-bill) of the CME observations (XFUND, 15:00 CT; known t + 12h)."""
    o = pl.read_parquet(XFUND / f"cme_obs_{coin}.parquet").filter(pl.col("basis_ann").is_finite()).sort("t")
    t = o["t"].to_numpy().astype(np.int64)
    tb = np.array([tbill_month_rule(d, monthly) for d in o["date"].to_list()])
    x = o["basis_ann"].to_numpy() - tb
    return t + CME_LAG_MS, t, x


def alt(lk, source: str, entity: str, series: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = lk.read_asof("alt_series", AS_OF, symbols=[entity], filters={"source": source, "series_id": series},
                     columns=["event_ts", "known_ts", "value"]).sort("event_ts")
    return _ms(a["known_ts"]), _ms(a["event_ts"]), a["value"].cast(pl.Float64).to_numpy()


def factor_frame(sym: str, lk=None, monthly=None) -> pl.DataFrame:
    """8h-origin frame of x1..x5, z1..z5, F (standardised average) for one major."""
    lk = lk or _lake()
    monthly = monthly or tbill_monthly(lk)
    coin = COIN[sym]
    ft = pl.read_parquet(FUNDR_FEAT / f"{sym}.parquet").filter(pl.col("close_ms") % (8 * C.H) == 0).sort("close_ms")
    t = ft["close_ms"].to_numpy().astype(np.int64)
    x1 = ft["f24"].to_numpy().astype(float)
    kn, ev, v = alt(lk, "deribit", coin, "perp_funding_8h")
    d0 = C.asof_value(kn, ev, v, t, DER_STALE_MS)
    d1 = C.asof_value(kn, ev, v, t - 8 * C.H, DER_STALE_MS)
    d2 = C.asof_value(kn, ev, v, t - 16 * C.H, DER_STALE_MS)
    x2 = np.where(np.isfinite(d0), np.nanmean(np.vstack([d0, d1, d2]), axis=0), np.nan) if len(t) else d0
    ck, ce, cx = cme_inputs(coin, monthly)
    x3 = C.asof_value(ck, ce, cx, t, CME_STALE_MS + CME_LAG_MS)
    rk, re_, rv = alt(lk, "deribit_svi", coin, "iv_rr25_30")
    x4 = C.asof_value(rk, re_, rv, t, RR_STALE_MS)
    x5 = ft["ls"].to_numpy().astype(float)
    X = np.column_stack([x1, x2, x3, x4, x5])
    Z = np.column_stack([C.trailing_z(t, X[:, k]) for k in range(5)])
    cols = {"t": t, "sym": [sym] * len(t)}
    for k, nm in enumerate(INPUTS):
        cols[nm] = X[:, k]
        cols["z" + str(k + 1)] = Z[:, k]
    cols["F"] = C.avg_factor(Z)
    return pl.DataFrame(cols)


def taker_imbalance(sym: str, t: np.ndarray) -> np.ndarray:
    """TI(t) = sum bq / sum qv - 0.5 over Binance 1h bars closing in (t - 24h, t] (close = open ts + 1h); NaN if < 20 bars."""
    p = BN1H / f"{sym}.parquet"
    if not p.exists():
        return np.full(len(t), np.nan)
    b = pl.read_parquet(p, columns=["ts", "qv", "bq"]).sort("ts")
    close = b["ts"].to_numpy().astype(np.int64) + C.H
    qv, bq = b["qv"].to_numpy().astype(float), b["bq"].to_numpy().astype(float)
    ok = np.isfinite(qv) & np.isfinite(bq) & (qv > 0)
    qv, bq = np.where(ok, qv, 0.0), np.where(ok, bq, 0.0)
    cq, cb, cn = np.r_[0.0, np.cumsum(qv)], np.r_[0.0, np.cumsum(bq)], np.r_[0, np.cumsum(ok)]
    hi = np.searchsorted(close, t, side="right")
    lo = np.searchsorted(close, t - 24 * C.H, side="right")
    n = cn[hi] - cn[lo]
    sq = cq[hi] - cq[lo]
    out = np.full(len(t), np.nan)
    good = (n >= 20) & (sq > 0)
    out[good] = (cb[hi] - cb[lo])[good] / sq[good] - 0.5
    return out


def main() -> None:
    from ai_trader.research.fundr import data as FD

    lk = _lake()
    monthly = tbill_monthly(lk)
    cov = {}
    for sym in C.MAJORS:
        fr = factor_frame(sym, lk, monthly)
        fr.write_parquet(C.out(f"factor_{sym}.parquet"))
        cov[sym] = {nm: {"n_finite": int(np.isfinite(fr[nm].to_numpy()).sum()),
                         "first": str(datetime.fromtimestamp(int(fr.filter(pl.col(nm).is_not_nan())["t"].min()) / 1000, UTC).date())}
                    for nm in (*INPUTS, "z1", "z2", "z3", "z4", "z5", "F")}
        cov[sym]["n_rows"] = fr.height
        print(sym, cov[sym]["F"], flush=True)
    rows = []
    for sym in FD.L20:
        ft = pl.read_parquet(FUNDR_FEAT / f"{sym}.parquet").filter(pl.col("close_ms") % (8 * C.H) == 0)
        t = ft["close_ms"].to_numpy().astype(np.int64)
        rows.append(pl.DataFrame({"t": t, "sym": [sym] * len(t), "ti": taker_imbalance(sym, t)}))
    ti = pl.concat(rows)
    ti.write_parquet(C.out("ti.parquet"))
    cov["ti_finite"] = int(ti["ti"].is_not_nan().sum())
    C.save("data_coverage.json", cov)


if __name__ == "__main__":
    main()
