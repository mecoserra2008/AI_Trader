"""OPTW2 family P (amendment 9): option-derived signals executed only on the perp with maker orders.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.perp COIN
      -> data/research/optw2/perp/<coin>_signals.parquet (daily 08:00 signal inputs)
         data/research/optw2/perp/<coin>_daily.parquet   (daily net USD per variant P1, P2a, P2b, plus gross / cost / funding)

Signal at D 08:00 from the 08:00 surface (fit on S(D, 07)) and the RVX M2 24h forecast at origin D 08:00:
  P1  VRP1 = sigma_ATM(1 d) - sqrt(365 F24_M2); P2a VRP7 = sigma_ATM(7 d) - sqrt(365 F24_M2); P2b RR25(7 d) (long iff put-rich).
  z vs the previous 182 daily values (>= 91 present); P1 / P2a: +1 iff z > 0.5, -1 iff z < -0.5; P2b: +1 iff z < -0.5, -1 iff z > 0.5.
Position q = side x CAP x (0.10 / sqrt(365)) / sqrt(F24_M2) / S (10 % annual target), traded at D 08:00 as a post-only order at
the hourly open: filled iff the Binance 1m price trades 1 bp through within the hour (maker 2 bp), else crossed at the next hourly
open (taker 7.5 bp). Held to the next 08:00. Funding on the position. Research / paper only.
"""

from __future__ import annotations

import math
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw1 import core as K1
from ai_trader.research.optw2 import books as BK
from ai_trader.research.optw2 import surface as SF

OUT = SF.OUT / "perp"
H_MS, DAY_MS = 3_600_000, 86_400_000
FIRST = {"BTC": date(2022, 4, 2), "ETH": date(2024, 11, 22)}
LAST = {"BTC": date(2026, 12, 3), "ETH": date(2026, 12, 22)}


def signals(ctx: BK.Ctx, coin: str) -> pl.DataFrame:
    rows = []
    d = FIRST[coin]
    while d <= LAST[coin]:
        t = BK.ms_of(d, 8)
        S = ctx.S_at(t)
        surf = ctx.surface_for(d, 8)
        f24 = ctx.fc.at(t, "M2")
        r = {"day": d, "S": S, "f24": f24}
        if S is not None and surf:
            p1, a1, _ = BK.tenor_metric(surf, S, t, 1.0)
            p7, a7, c7 = BK.tenor_metric(surf, S, t, 7.0)
            fv = math.sqrt(365.0 * f24) if np.isfinite(f24) else float("nan")
            r.update(atm1=a1, atm7=a7, rr7=c7 - p7, vrp1=a1 - fv, vrp7=a7 - fv)
        rows.append(r)
        d += timedelta(days=1)
    return pl.DataFrame(rows, infer_schema_length=None)


def zscore(x: np.ndarray, n: int = 182, need: int = 91) -> np.ndarray:
    z = np.full(len(x), np.nan)
    for i in range(len(x)):
        h = x[max(0, i - n): i]
        h = h[np.isfinite(h)]
        if len(h) >= need and np.isfinite(x[i]):
            sd = h.std(ddof=1)
            z[i] = (x[i] - h.mean()) / sd if sd > 0 else np.nan
    return z


def sides(sig: pl.DataFrame) -> dict[str, np.ndarray]:
    z1, z7, zr = (zscore(sig[c].to_numpy().astype(float)) for c in ("vrp1", "vrp7", "rr7"))
    f = lambda z, s: np.where(z > 0.5, s, np.where(z < -0.5, -s, 0.0))
    return {"P1": np.nan_to_num(f(z1, 1.0)), "P2a": np.nan_to_num(f(z7, 1.0)), "P2b": np.nan_to_num(f(zr, -1.0))}


def simulate(ctx: BK.Ctx, sig: pl.DataFrame, side: np.ndarray) -> pl.DataFrame:
    """Daily net USD of the side series (date D = window D 08:00 -> D+1 08:00)."""
    days = sig["day"].to_list()
    S_ = sig["S"].to_list()
    f24 = sig["f24"].to_numpy().astype(float)
    out = []
    h = 0.0
    pend = None
    for i, d in enumerate(days):
        t0 = BK.ms_of(d, 8)
        path = ctx.path(t0, 24)
        if path is None or S_[i] is None:
            out.append((d, 0.0, 0.0, 0.0, 0.0, abs(h) > 0, 0.0))
            continue
        tgt = side[i] * BK.CAP * (0.10 / math.sqrt(365.0)) / math.sqrt(f24[i]) / path[0] if (np.isfinite(f24[i]) and side[i] != 0) else 0.0
        fb, fs = ctx.flags(t0, 25)
        pnl = cost = fund = 0.0
        pos = np.zeros(25)
        for k in range(24):
            Sk = path[k]
            if pend is not None:
                cost += K1.TAKER * Sk * abs(pend - h)
                h, pend = pend, None
            if k == 0 and abs(tgt - h) > 1e-12:
                dq = tgt - h
                fill = (fb is not None and bool(fb[0])) if dq > 0 else (fs is not None and bool(fs[0]))
                if fill:
                    cost += K1.MAKER * Sk * abs(dq)
                    h = tgt
                else:
                    pend = tgt
            pos[k] = h
            pnl += h * (path[k + 1] - path[k])
        fund = float(BK.funding_hourly(pos, path, t0, ctx.f_ms, ctx.f_rate, 24).sum())
        ug = (BK.CAP * (0.10 / math.sqrt(365.0)) / math.sqrt(f24[i]) / path[0]) * (path[24] - path[0]) if np.isfinite(f24[i]) else 0.0
        out.append((d, pnl, cost, fund, pnl - cost - fund, abs(h) > 0, ug))
    return pl.DataFrame(out, schema=["day", "gross", "cost", "funding", "net", "active", "unit_long_gross"], orient="row")


def run(coin: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = BK.Ctx(coin)
    sig = signals(ctx, coin)
    sig.write_parquet(OUT / f"{coin}_signals.parquet")
    sd = sides(sig)
    parts = []
    for k, s in sd.items():
        parts.append(simulate(ctx, sig, s).with_columns(pl.lit(k).alias("variant"), pl.Series("side", s)))
    pl.concat(parts).write_parquet(OUT / f"{coin}_daily.parquet")
    print("done", coin)


if __name__ == "__main__":
    run(sys.argv[1])
