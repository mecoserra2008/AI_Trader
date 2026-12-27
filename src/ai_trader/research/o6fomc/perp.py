"""O6FOMC perp-side context (H-O6F-P1, H-O6F-P2, D-O6F-P3): realised variance and vol-standardised drift of the BTC / ETH
perps around scheduled FOMC statements, from the optw3 perp hourly opens (Bybit / Binance splice, 2020-01-01 ..).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.o6fomc.perp
      -> data/research/o6fomc/perp.parquet  one row per (coin, event D, day m): RV over [m 08:00, m+1 08:00), z_pre, z_post, |z|
"""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.o6fomc import events as EV
from ai_trader.research.optw3 import common as CM

SIG_DAYS = 30


class Perp:
    def __init__(self, coin: str):
        z = np.load(CM.OUT / "cache" / f"{coin}_perp.npz")
        self.ms, self.op = z["ms"].astype(np.int64), z["op"].astype(float)

    def at(self, t: int) -> float | None:
        j = int(np.searchsorted(self.ms, t))
        return float(self.op[j]) if j < len(self.ms) and self.ms[j] == t else None

    def seg(self, a: int, b: int) -> np.ndarray | None:
        """Opens at a, a+1h, ..., b (inclusive) if complete."""
        j0, j1 = np.searchsorted(self.ms, [a, b])
        if j1 >= len(self.ms) or self.ms[j0] != a or self.ms[j1] != b or (j1 - j0) != (b - a) // EV.H_MS:
            return None
        return self.op[j0: j1 + 1]

    def sigma_1h(self, t_end: int, days: int = SIG_DAYS) -> float:
        p = self.seg(t_end - days * EV.DAY_MS, t_end)
        if p is None:
            return float("nan")
        return float(np.std(np.diff(np.log(p)), ddof=1))


def rec(P: Perp, m, off: int) -> dict:
    t0 = EV.ms_of(m, 8)
    p = P.seg(t0, t0 + EV.DAY_MS)
    out = {"rv": float(np.sum(np.diff(np.log(p)) ** 2)) if p is not None else float("nan")}
    ts = EV.ms_of(m) + (off // EV.H_MS) * EV.H_MS                     # statement-equivalent hour (rounded down)
    s_pre = P.sigma_1h(ts - 24 * EV.H_MS)
    a, b, c = P.at(ts - 24 * EV.H_MS), P.at(ts), P.at(EV.ms_of(m + timedelta(days=1), 8))
    hrs_post = (EV.ms_of(m + timedelta(days=1), 8) - ts) / EV.H_MS
    out["z_pre"] = math.log(b / a) / (s_pre * math.sqrt(24)) if a and b and np.isfinite(s_pre) and s_pre > 0 else float("nan")
    out["z_post"] = math.log(c / b) / (s_pre * math.sqrt(hrs_post)) if b and c and np.isfinite(s_pre) and s_pre > 0 else float("nan")
    s0 = P.sigma_1h(t0)
    d0, d1 = P.at(t0), P.at(t0 + EV.DAY_MS)
    out["absz_w"] = abs(math.log(d1 / d0)) / (s0 * math.sqrt(24)) if d0 and d1 and np.isfinite(s0) and s0 > 0 else float("nan")
    out["sig_pre"] = s_pre
    return out


def build() -> pl.DataFrame:
    sched, every = EV.schedule()
    rows = []
    for coin in ("BTC", "ETH"):
        P = Perp(coin)
        last = int(P.ms[-1])
        for D, stmt in sched:
            if EV.ms_of(D) < int(P.ms[0]) or EV.ms_of(D + timedelta(days=1), 8) > last:
                continue
            off = stmt - EV.ms_of(D)
            for m in [D] + EV.matched_days(D, every):
                if EV.ms_of(m + timedelta(days=1), 8) > last or EV.ms_of(m) < int(P.ms[0]):
                    continue
                rows.append({"coin": coin, "event": D, "day": m, "is_event": m == D, **rec(P, m, off)})
    df = pl.DataFrame(rows, infer_schema_length=None)
    EV.OUT.mkdir(parents=True, exist_ok=True)
    df.write_parquet(EV.OUT / "perp.parquet")
    return df


if __name__ == "__main__":
    print(build().shape)
