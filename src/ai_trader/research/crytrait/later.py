"""TRT-WKND-COIN-L and TRT-VR-COIN-L (IP-1 later reads of TRT-WKND-COIN and TRT-VR-COIN), frozen at the CRYTRAIT premise commit.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name crytrait_l -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.crytrait.later wknd|vr

Both refuse to run before 2027-07-08 00:00 UTC. Windows: predictor 2025-07-01 .. 2027-01-01 (18 months), forward target
2027-01-01 .. 2027-07-01 (6 months). The statistic, controls, floors and rule are the parents' (common.trait_test with the
parent's target / lower-bound / contradiction bars); fewer than 10 units -> inconclusive.

TRT-WKND-COIN-L: allperp daily klines as refreshed by the desk's allperp collector at the read (crypto types; closed perps
included); the refusal also fires unless every allperp symbol type file reaches the bar opening 2027-06-30. Primary weekend
statistic = premise.json wknd_primary; floors 30 weekend / 60 weekday days per window (the ideation's).
TRT-VR-COIN-L: ln VR(6) of 4h log returns on the lake's crypto perps (Lake.read_asof('bars', 2027-07-08 01:00 UTC), bybit
LAST 4h; symbols with a 4h bar in the week before the read), >= 120 returns per window; units are the lake's survivors at
the read (disclosed: TRX C's point-in-time membership does not extend past 2026-12).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import polars as pl

from ai_trader.research.crytrait import common as C
from ai_trader.research.crytrait import data as D

AS_OF = datetime(2027, 7, 8, 1, 0, tzinfo=UTC)


def _refuse(now_ms: int | None) -> dict:
    now_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < C.L_READ:
        raise SystemExit("CRYTRAIT later reads refuse to run before 2027-07-08 00:00 UTC")
    return C.gate()


def _verdict(T: pl.DataFrame, col: str, hid: str, seed: int) -> dict:
    if T.height < 10:
        return {"n": T.height, "rho": None, "verdict": "inconclusive", "note": "fewer than 10 units"}
    ctrl = D.CTRL_W if hid == "TRT-WKND-COIN" else D.CTRL
    return C.trait_test(T[col].to_numpy(), D.X(T, "", ctrl), T[f"{col}_2"].to_numpy(), D.X(T, "_2", ctrl), hid, seed=seed)


def wknd(now_ms: int | None = None) -> dict:
    pr = _refuse(now_ms)
    P = D.daily_panel(end_ms=C.L_WINDOWS[2])
    if P.height == 0 or int(P["t"].max()) < C.L_WINDOWS[2] - C.DAY:
        raise SystemExit("TRT-WKND-COIN-L: allperp daily klines do not reach 2027-06-30 (refresh needed at the read)")
    fl = {"wk1": C.SPEC_WK, "wd1": C.SPEC_WD, "wk2": C.SPEC_WK, "wd2": C.SPEC_WD}
    T = D.wknd_table(P, C.L_WINDOWS, fl)
    res = {"id": "TRT-WKND-COIN-L", "windows": [C.iso(x) for x in C.L_WINDOWS], "primary_col": pr["wknd_primary"], "n": T.height,
           "test": _verdict(T, pr["wknd_primary"], "TRT-WKND-COIN", C.SEED + 5001)}
    C.save("res_later_wknd.json", res)
    return res


def vr(now_ms: int | None = None) -> dict:
    _refuse(now_ms)
    syms = D.lake_crypto_symbols("4h", AS_OF)
    P = D.lake_panel(syms, "4h", AS_OF, C.L_WINDOWS[2])
    T = D.vr_table(P, C.L_WINDOWS, C.Q_4H, C.SPEC_VR, C.SPEC_VR, member_h1=False)
    res = {"id": "TRT-VR-COIN-L", "windows": [C.iso(x) for x in C.L_WINDOWS], "lake_symbols": len(syms), "n": T.height,
           "test": _verdict(T, "ln_vr", "TRT-VR-COIN", C.SEED + 5002)}
    C.save("res_later_vr.json", res)
    return res


if __name__ == "__main__":
    print({"wknd": wknd, "vr": vr}[sys.argv[1]]())
