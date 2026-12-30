"""SIGHAR later read OSA-HAR1D-L (frozen at the premise commit). Refuses before 2027-07-08 00:00 UTC or without the premise's all_pass.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sighar.later [--record]

OSA-HAR1D-BYNEW's statistic (stats.seg_eval: H = tools.market_state's printed HAR-1d variance via data.coin_origins, short fits
included, har_unavailable dropped and counted; A = 1.33 x 24 sigma_1h^2; QLIKE day means on RV24; z_d = QL_H - 0.99 QL_A, NW lag
7; supports iff zbar + m_pass SE < 0, contradicts iff dbar - m_contra SE_d > 0, with OSA-HAR1D-BYNEW's registered HO multipliers
common.M_PASS / M_CONTRA['OSA-HAR1D-BYNEW']['HO'], a half-year design like the by1h holdout) on bn1h 00:00 UTC origins 2027-01-01 .. 2027-06-30 (RV24
complete by 2027-07-01 00:00). Bars: bn1h main + refresh files as on disk at the read (stresscorr.data.read_bn1h; a refresh of
bn1h_refresh through 2027-06-30 is a download and the user's decision), bars opening before 2027-07-01, READAUD's filler rule
(stresscorr.data.valid_bars), DESKXR's primary coin set (deskxr.data.bn_coins) and builder (deskxr.data.frame_from_bars, listing
burn-in only for files starting after 2021-01-01). The HAR history is every bar on disk before 2027-07-01 (2021 .. ), so every
coin's HAR is the default fit. Data-failed (inconclusive, run false) if fewer than 100 coins have a bar opening at or after
2027-06-30 23:00 UTC.
"""

from __future__ import annotations

import gc
import sys
from datetime import UTC, datetime

import polars as pl

from ai_trader.research.sighar import common as C
from ai_trader.research.sighar import data as D
from ai_trader.research.sighar import stats as S


def read_l(record: bool = False) -> dict:
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.deskxr.common import BN_FILE_START
    from ai_trader.research.stresscorr.data import read_bn1h, valid_bars

    if datetime.now(UTC) < C.LATER_READ:
        raise SystemExit(f"OSA-HAR1D-L reads on or after {C.LATER_READ.isoformat()}")
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("SIGHAR later: premise all_pass missing")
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
        do_burn = bool(int(raw["ts"].min()) > C.ms(BN_FILE_START))
        o, _ = D.coin_origins(sym, True, frame=DXD.frame_from_bars(b, do_burn))
        parts.append(o.filter((pl.col("ts") >= C.ms(C.LATER[0])) & (pl.col("ts") < end)))
        del raw, b
        gc.collect()
    df = pl.concat(parts) if parts else pl.DataFrame()
    ok = late >= 100 and df.height > 0
    dropped = int(df["har_var"].is_null().sum()) if df.height else 0
    if ok:
        x = df.filter(pl.col("har_var").is_not_null())
        cell = S.seg_eval(x["ts"].to_numpy(), x["rv24"].to_numpy(), x["har_var"].to_numpy(), C.FACTOR * 24.0 * x["sigma_1h"].to_numpy() ** 2,
                          m_pass=C.M_PASS["OSA-HAR1D-BYNEW"]["HO"], m_contra=C.M_CONTRA["OSA-HAR1D-BYNEW"]["HO"])
    else:
        cell = {"pass": False, "contra": False}
    v = S.seg_verdict(cell)
    out = {"id": "OSA-HAR1D-L", "coins_late": late, "data_ok": ok, "har_unavailable_dropped": dropped, "cell": cell, "verdict": v}
    C.save("later_l.json", out)
    if record:
        C.record("OSA-HAR1D-L", "clean_holdout", v, {**cell, "data_ok": ok, "coins_late": late, "run": ok, "har_unavailable_dropped": dropped},
                 note="SIGHAR later read (sighar.later.read_l)")
    return out


if __name__ == "__main__":
    print(read_l(record="--record" in sys.argv[1:]))
