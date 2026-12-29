"""CORR data: the hourly L-universe panel and the daily origin table (point-in-time; Lake.read_asof only).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name corr -- \
        .venv/Scripts/python.exe -m ai_trader.research.corr.data
        -> data/research/corr/panel.npz (hourly arrays), data/research/corr/origins.parquet (per-origin realised measures,
           members, conditioners)

Timing (block CORR: every input known_ts <= origin d, 00:00 UTC): a 1h bar with event_ts e closes at e + 1h and is known
2 s later, so at origin d the last usable bar has event_ts d - 2h. Trailing windows therefore end at d - 1h (the close of
that bar): rho_k = hours with event_ts in [d - 1h - k, d - 1h). Funding is usable when known_ts <= d, 4h OI when known_ts <= d
(event + 4h + 2 s), DVOL when known_ts <= d (event + 1h + 2 s). The target window is event_ts in [d, d + 168h).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.corr import common as C

AS_OF = datetime(2026, 12, 29, tzinfo=UTC)
T0 = pd.Timestamp("2020-04-01")
T1 = pd.Timestamp("2026-12-29")                         # grid end (exclusive)
FIRST_ORIGIN = pd.Timestamp("2020-05-01")
WINDOWS = {"1d": 24, "3d": 72, "7d": 168, "14d": 336, "30d": 720, "60d": 1440}


def universe() -> list[str]:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L

    return list(UNIVERSE_L)


def grid() -> pd.DatetimeIndex:
    return pd.date_range(T0, T1, freq="h", inclusive="left")


def _ms(ts) -> np.ndarray:
    return (pd.DatetimeIndex(ts).as_unit("ms").asi8)


def asof_on_grid(known_ms: np.ndarray, values: np.ndarray, at_ms: np.ndarray) -> np.ndarray:
    """Value with the latest known_ts <= each instant (NaN before the first)."""
    o = np.argsort(known_ms, kind="stable")
    k, v = known_ms[o], values[o]
    j = np.searchsorted(k, at_ms, "right") - 1
    return np.where(j >= 0, v[np.clip(j, 0, None)], np.nan)


def build_panel() -> dict:
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    lk = Lake()
    G = grid()
    gms = _ms(G)
    T, syms = len(G), universe()
    n = len(syms)
    Z = np.full((T, n), np.nan)
    CL = np.full((T, n), np.nan)
    TU = np.full((T, n), np.nan)
    VALID = np.zeros((T, n), bool)        # a usable (post burn-in, sane) bar exists at this event hour
    known_max_lag = 0.0
    inst = gms + C.HOUR_MS                # instant at the END of each grid hour (as-of reads)
    FUND = np.full((T, n), np.nan)
    OI = np.full((T, n), np.nan)
    for j, s in enumerate(syms):
        df = market_frame(s, "1h", AS_OF, lake=lk, funding=False, oi=False)
        ev = _ms(df["event_ts"].to_pandas())
        kn = _ms(df["known_ts"].to_pandas())
        cl = _ms(df["close_ts"].to_pandas())
        known_max_lag = max(known_max_lag, float(np.max(kn - cl)) / 1000.0)
        pos = ((ev - gms[0]) // C.HOUR_MS).astype(np.int64)
        ok = (pos >= 0) & (pos < T)
        z = df["z"].to_numpy().astype(float)
        gap = np.r_[True, np.diff(ev) != C.HOUR_MS]
        z[gap] = np.nan
        z = np.clip(z, -C.WINSOR, C.WINSOR)
        Z[pos[ok], j] = z[ok]
        CL[pos[ok], j] = df["close"].to_numpy().astype(float)[ok]
        TU[pos[ok], j] = df["turnover"].to_numpy().astype(float)[ok]
        VALID[pos[ok], j] = True
        f = lk.read_asof("funding", AS_OF, symbols=[s], filters={"venue": "bybit"})
        if f.height:
            FUND[:, j] = asof_on_grid(_ms(f["known_ts"].to_pandas()), f["rate"].to_numpy().astype(float), inst)
        o = lk.read_asof("open_interest", AS_OF, symbols=[s], filters={"venue": "bybit", "interval": "4h"})
        if o.height:
            OI[:, j] = asof_on_grid(_ms(o["known_ts"].to_pandas()), o["open_interest"].to_numpy().astype(float), inst)
        print(s, int(VALID[:, j].sum()), flush=True)
    dv = lk.read_asof("alt_series", AS_OF, filters={"source": "deribit", "series_id": "dvol_close", "entity": "BTC"})
    DV = asof_on_grid(_ms(dv["known_ts"].to_pandas()), dv["value"].to_numpy().astype(float), inst)
    return {"G": gms, "Z": Z, "CL": CL, "TU": TU, "VALID": VALID, "FUND": FUND, "OI": OI, "DV": DV, "syms": np.array(syms),
            "known_max_lag_s": known_max_lag}


# ====================================================================== origins
def members_at(P: dict, i_end: int) -> np.ndarray:
    """Membership at the origin whose last usable bar is grid row i_end - 1 (event d - 2h): >= MIN_BARS valid bars up to
    there and mean daily turnover over the previous 30 days (720 bars) >= TURN_FLOOR."""
    nb = P["VALID"][:i_end].sum(0)
    tu = np.nansum(P["TU"][max(0, i_end - 720):i_end], 0) / 30.0
    return (nb >= C.MIN_BARS) & (tu >= C.TURN_FLOOR)


def rho_window(Z: np.ndarray, a: int, b: int, mem: np.ndarray) -> float:
    if mem.sum() < 2 or a < 0:
        return float("nan")
    return C.mean_offdiag(C.pair_corr(Z[a:b][:, mem]))


def origin_table(P: dict) -> pd.DataFrame:
    G = P["G"]
    Z = P["Z"]
    syms = list(P["syms"])
    b = syms.index("BTCUSDT")
    days = pd.date_range(FIRST_ORIGIN, pd.Timestamp(T1) - pd.Timedelta(days=1), freq="D")
    rows = []
    for d in days:
        i_d = int((d.value // 10**6 - G[0]) // C.HOUR_MS)          # grid row of event_ts = d
        i_end = i_d - 1                                              # trailing windows end at event d - 1h (exclusive)
        mem = members_at(P, i_end)
        r = {"origin": d, "n_mem": int(mem.sum()), "members": ",".join(np.array(syms)[mem])}
        if mem.sum() >= 2:
            for k, h in WINDOWS.items():
                r[f"rho_{k}"] = rho_window(Z, i_end - h, i_end, mem)
            for k, h in (("fwd1d", 24), ("fwd3d", 72), ("fwd7d", 168), ("fwd14d", 336)):
                r[f"rho_{k}"] = rho_window(Z, i_d, i_d + h, mem) if i_d + h <= len(G) else float("nan")
                r[f"cov_{k}"] = float(np.isfinite(Z[i_d:i_d + h][:, mem]).mean()) if i_d + h <= len(G) else 0.0
        # conditioners (instant = END of grid row i_end - 1 = d - 1h for bars; as-of arrays are stamped at row end)
        inst_row = i_d - 1                                           # as-of value at instant d (row d-1h ends at d)
        r["dvol"] = float(P["DV"][inst_row])
        F = P["FUND"][inst_row - 720:inst_row + 1][:, mem]
        if mem.sum() >= 2:
            mu, sd = np.nanmean(F[:-1], 0), np.nanstd(F[:-1], 0, ddof=1)
            zf = (F[-1] - mu) / np.where(sd > 0, sd, np.nan)
            r["fd"] = float(np.nanstd(zf, ddof=1)) if np.isfinite(zf).sum() >= 3 else float("nan")
            O = P["OI"][:, mem]
            with np.errstate(invalid="ignore", divide="ignore"):
                ch = np.log(O[inst_row] / O[inst_row - 72])
            r["oi72"] = float(np.nanmedian(ch)) if np.isfinite(ch).sum() >= 3 else float("nan")
        cb = P["CL"][:, b]
        last = i_end - 1                                             # last usable BTC bar (event d - 2h, close d - 1h)
        c_now, c_24 = cb[last], cb[last - 24]
        dr = np.log(cb[last - 24 * np.arange(0, 31)][:-1] / cb[last - 24 * np.arange(1, 31)])
        sd = np.nanstd(dr, ddof=1)
        r["babs"] = float(abs(np.log(c_now / c_24)) / sd) if np.isfinite(sd) and sd > 0 else float("nan")
        rows.append(r)
    return pd.DataFrame(rows).set_index("origin")


def main(argv=None) -> int:
    P = build_panel()
    np.savez_compressed(C.guard(C.OUT / "panel.npz"), **P)
    O = origin_table(P)
    O.to_parquet(C.guard(C.OUT / "origins.parquet"))
    meta = {"as_of": AS_OF.isoformat(), "rows": int(len(O)), "known_max_lag_s": P["known_max_lag_s"],
            "first_6": str(O.index[O["n_mem"] >= C.MIN_MEMBERS].min()), "built": datetime.now(UTC).isoformat()}
    C.guard(C.OUT / "data_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
