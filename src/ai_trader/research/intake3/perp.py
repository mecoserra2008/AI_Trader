"""INTAKE3 perp-side daily features (BTC / ETH): RV1 and HAR inputs from the optw3 perp hourly opens, the 24 h variance
ratio and ADV7 from the Binance 1m klines, DVOL at D 08:00 (lake, point in time), and the M-GEXP 4 h bars.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.intake3.perp
      -> data/research/intake3/perp_<coin>.parquet   one row per day D (decision D 08:00 UTC)
         data/research/intake3/bars4h_<coin>.parquet 4 h log returns on the 00/04/08/.. grid + trailing 30-day sigma
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from ai_trader.research.intake3 import common as C
from ai_trader.research.optw3 import common as CM
from ai_trader.research.strange1 import common as S1

D0, D1 = date(2024, 10, 1), date(2026, 12, 19)


def hourly(coin: str) -> pd.Series:
    z = np.load(CM.OUT / "cache" / f"{coin}_perp.npz")
    return pd.Series(z["op"].astype(float), index=z["ms"].astype(np.int64))


def rv_day(op: pd.Series, t0: int) -> float:
    p = op.reindex(np.arange(t0, t0 + 25 * C.H_MS, C.H_MS)).to_numpy()
    if np.isnan(p).any():
        return np.nan
    r = np.diff(np.log(p))
    return float(r @ r)


def dvol(coin: str) -> pd.Series:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    d = lk.read_asof("alt_series", datetime.now(UTC), symbols=[coin], filters={"series_id": "dvol_close"},
                     start=datetime(2024, 9, 1, tzinfo=UTC), columns=["event_ts", "value"])
    s = pd.Series(d["value"].to_numpy(), index=pd.to_datetime(d["event_ts"].to_numpy(), utc=True))
    return s.sort_index()


def build(coin: str) -> pd.DataFrame:
    op = hourly(coin)
    t0g, A = S1.binance_grid(C.PERP[coin])
    G = S1.Grid(t0g, A)
    Cl, Op = A["C"], A["O"]
    QV = np.nan_to_num(A["QV"].astype(np.float64))
    cq = np.r_[0.0, np.cumsum(QV)]
    dv = dvol(coin)
    rows = []
    d = D0
    while d <= D1:
        t8 = C.ms_of(d, 8)
        rec = {"day": pd.Timestamp(d), "rv1_h": rv_day(op, t8), "rv0_h": rv_day(op, t8 - C.DAY_MS)}
        # 24 h variance ratio from 1m closes: 5m and 1h log returns over [t8, t8 + 24 h)
        i0 = (t8 - t0g) // S1.M
        if 0 < i0 and i0 + 1440 <= len(Cl):
            c = Cl[i0 - 1: i0 + 1440]          # close of the minute before t8, then 1440 closes
            pres = np.isfinite(c).mean()
            if pres >= 0.9:
                cc = pd.Series(c).ffill().to_numpy()
                r5 = np.diff(np.log(cc[::5]))
                r60 = np.diff(np.log(cc[::60]))
                rec["vr"] = float((r60 @ r60) / (r5 @ r5)) if (r5 @ r5) > 0 else np.nan
                rec["rv5m"] = float(r5 @ r5)
            a7 = i0 - 7 * 1440
            if a7 >= 0:
                rec["adv7"] = float((cq[i0] - cq[a7]) / 7.0)
        # DVOL at D 08:00 (value of the hour starting 07:00 or the 08:00 print, whichever is the last known <= 08:00)
        ts = pd.Timestamp(t8, unit="ms", tz="UTC")
        w = dv.loc[ts - pd.Timedelta(hours=3): ts]
        rec["dvol"] = float(w.iloc[-1]) if len(w) else np.nan
        # perp log return over [D-1 08:00, D 08:00)
        a, b = op.get(t8 - C.DAY_MS), op.get(t8)
        rec["r_prev"] = float(np.log(b / a)) if a and b else np.nan
        rows.append(rec)
        d += timedelta(days=1)
    df = pd.DataFrame(rows).set_index("day")
    # HAR inputs: past daily RVs (hourly construction) known at D 08:00
    rv = df["rv0_h"]                            # RV over [D-1 08:00, D 08:00)
    df["har_d"] = np.log(rv)
    df["har_w"] = np.log(rv.rolling(7, min_periods=6).mean())
    df["har_m"] = np.log(rv.rolling(30, min_periods=25).mean())
    df.reset_index().to_parquet(C.out(f"perp_{coin}.parquet"))
    # 4 h bars on the 00/04/08 grid from the 1m grid
    h4 = 4 * C.H_MS
    s = ((t0g + h4 - 1) // h4) * h4
    starts = np.arange(s, t0g + len(Cl) * S1.M - h4 + 1, h4)
    r4 = G.ret(starts, starts + h4)
    b4 = pd.DataFrame({"t": starts, "r": r4})
    b4["sig30"] = b4["r"].shift(1).rolling(180, min_periods=150).std()
    b4.to_parquet(C.out(f"bars4h_{coin}.parquet"))
    return df


if __name__ == "__main__":
    for c in C.COINS:
        print(c, build(c).shape, flush=True)
