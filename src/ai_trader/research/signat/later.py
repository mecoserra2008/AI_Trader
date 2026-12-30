"""SIGNAT IP-1 later read (frozen at the premise commit). Refuses before 2027-07-08 00:00 UTC or without the premise's all_pass.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.signat.later [--record]

OSA-SIG1D-NATIVE-L. OSA-SIG1D-NATIVE's statistic (stats.era_eval: corrected house 1.33 x 24 sigma_1h^2 vs native sigma_1d^2,
QLIKE day means on RV24, margin 1 %, NW lag 7; supports iff ub95 < 0, contradicts iff lb95 > 0) on origins 2027-01-01 00:00 ..
2027-06-30 00:00 UTC (RV24 complete by 2027-07-01 00:00). Bars: bn1h main + refresh files as on disk at the read
(stresscorr.data.read_bn1h; a refresh of bn1h_refresh through 2027-06-30 is a download and the user's decision), bars opening
before 2027-07-01, READAUD's filler rule (stresscorr.data.valid_bars), the primary coin set (deskxr.data.bn_coins), DESKXR's
builder (deskxr.data.frame_from_bars) and data.coin_origins. Data-failed (inconclusive, run false) if fewer than 100 coins have
a bar opening at or after 2027-06-30 23:00 UTC.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import polars as pl

from ai_trader.research.signat import common as C
from ai_trader.research.signat import data as D
from ai_trader.research.signat import stats as S


def read_l(record: bool = False) -> dict:
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.stresscorr.data import read_bn1h, valid_bars

    if datetime.now(UTC) < C.LATER_READ:
        raise SystemExit(f"OSA-SIG1D-NATIVE-L reads on or after {C.LATER_READ.isoformat()}")
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("SIGNAT later: premise all_pass missing")
    end = C.ms(C.LATER[1])
    parts, late = [], 0
    for sym in DXD.bn_coins(primary=True):
        raw, _ = read_bn1h(sym)
        raw = raw.filter(pl.col("ts") < end)
        if raw.height == 0:
            continue
        raw = raw.filter(pl.Series(valid_bars(raw)))
        late += int(raw["ts"].max() >= end - C.H1)
        b = raw.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                       pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                       "open", "high", "low", "close")
        do_burn = bool(int(raw["ts"].min()) > C.ms(datetime(2021, 1, 1, tzinfo=UTC)))
        o, _ = D.coin_origins(sym, True, frame=DXD.frame_from_bars(b, do_burn))
        parts.append(o.filter((pl.col("ts") >= C.ms(C.LATER[0])) & (pl.col("ts") < end)))
    df = pl.concat(parts) if parts else pl.DataFrame()
    ok = late >= 100 and df.height > 0
    if ok:
        cell = S.era_eval(df["ts"].to_numpy(), df["rv24"].to_numpy(), C.FACTOR * 24.0 * df["sigma_1h"].to_numpy() ** 2, df["sigma_1d"].to_numpy() ** 2)
    else:
        cell = {"pass": False, "contra": False}
    v = "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")
    out = {"id": "OSA-SIG1D-NATIVE-L", "coins_late": late, "data_ok": ok, "cell": cell, "verdict": v}
    C.save("later_l.json", out)
    if record:
        C.record("OSA-SIG1D-NATIVE-L", "clean_holdout", v, {**cell, "data_ok": ok, "coins_late": late, "run": ok}, note="SIGNAT later read (signat.later.read_l)")
    return out


if __name__ == "__main__":
    print(read_l(record="--record" in sys.argv[1:]))
