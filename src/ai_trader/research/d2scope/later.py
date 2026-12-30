"""D2SCOPE later read REP-D2FOMC-1H-L (IP-1; registered before any 2027 data; frozen at the D2SCOPE premise commit).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name d2scope_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.d2scope.later read [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2scope.later record <registration commit>

REP-D2FOMC-BN1H's statistic on the 2027 FOMC meetings, on the venue whose 1h bars the lake keeps updating (bn1h needs a
Binance refresh, the user's decision): the lake's Bybit linear LAST 1h bars (Lake.read_asof('bars', read time, venue bybit,
freq 1h), one row per open, known before the read time) of the 12 fixed symbols LATER_SYMS; r = ln(C / O) of the bar
opening 15:00 ET on each ET date of the grid 2026-08-01 .. 2027-12-31; FOMC rows of events.parquet with release_ms in
[2027-01-01, 2028-01-01) and the schedule known before the release; D2GATE's 8-baseline matching, pairs, 50 x trailing-median
winsorising (FOMC dates left out) and the ratio of sums by relgap.data.pairs_matrix with no warm-up and no unit mask (a symbol
without a valid release bar or < 4 valid baselines drops out of that pair); decision relgap.stats.calib_rule against 2,000
same-month placebo draws (relgap.placebo.pool / anchors, Tuesday .. Friday event-free days) with RR 1.2 injected, seed
SEED + 1500. Supports iff RR >= 1.5 and p < 0.05; contradicts iff p_low < 0.05; inconclusive otherwise or with fewer than
6 meetings carrying a pair (run true); data-failed (inconclusive, run false) if BTCUSDT has no bar opening on or after
2027-12-30 00:00 UTC. Refuses before 2028-01-10, without the D2SCOPE premise's all_pass (RB-1), or when a pinned source
changed (--allow-changed reads anyway and records every changed pin as a deviation). Companion: release-cluster bootstrap
(B 10,000, seed SEED + 1600).
"""

from __future__ import annotations

import hashlib
import inspect
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

LATER_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT",
              "DOTUSDT", "BNBUSDT")
GRID_D0, GRID_D1 = "2026-08-01", "2028-01-01"
READ_FROM = datetime(2028, 1, 10, tzinfo=UTC)
LATEST_MS = C.ms(2027, 12, 30)
MIN_MEETINGS = 6

PINS: dict[str, str] = {          # sha256 of the pinned sources and constants at registration (pins(); premise step e)
    "d2gate.common.baseline_days": "c34a67bc878f7e9d20847f619bdbac50ca043150fd29d83f63a3cd50364984e9",
    "d2gate.common.event_days": "7aae66d8deace82d25c222835c883c3f34139a8b20b1da2b9907b88c8f7a5db5",
    "d2scope.data.day_grid": "d62981472b63d3950f430405719af67927ed34b018a179c627ad40bc8fa290cc",
    "d2scope.data.et_hour_ms": "7fae8288897d82cb662d91823dbb5bddbf74a0d1a14d9710511b0b09e27807fe",
    "d2scope.later.bybit_matrix": "0549b0da1613a4167bfddfa32fc49a0a5659f46e43efe2317eff1bb70bfa3336",
    "d2scope.later.read": "a79f3da25661e98621c6dfc5f7eaf2927a2e6d13790683c4e24b9b707d103ead",
    "d2scope.stats.qmle": "1f0044b3bed9f1ba8947ca6781aaee7687256f9b92dd9a4e948706ed0976be49",
    "relgap.common.baseline_ks": "6f7175b6494d3f7695e0200252d55d6864b7b8b52e6ea6fadf20ced4137180c2",
    "relgap.common.et_ms": "6bcc40a548a0ec706087dbac6d351141bf07ce07d2f26bb6bdbebfad0cf47a73",
    "relgap.common.releases": "4f5e31b619d83a417a15197864a42f6764ad97eb9db2fccc5b4ac3405a530749",
    "relgap.data.anchors_for": "05f95025123f6c1ec9431bd8b3bb5f0c681f383586da2162f82d27856e30b671",
    "relgap.data.pairs_matrix": "d7a6882c4731bef69f83d8c300575a17ca08457511bd8a7a6224ead8c8164999",
    "relgap.data.trailing_median": "a7c3425f7b47576751a51d073041d802050f1bf2e8e02a946875b1f7fce7c5bc",
    "relgap.placebo.anchors": "0a671fb3683975befbf94c3d74e69a9afe8fdeda8333f8680998709f12d79446",
    "relgap.placebo.pool": "310faa9f2f19c28917b93fbfb4869fa07d925362b47e14d06233228761bf10d4",
    "relgap.stats.calib_rule": "8c4f481fdfa61365a6d9e9eca8dc93b761b5460ada1ec85c9965c7ff52c22c31",
    "relgap.stats.rr_test": "8f719ec11b1d27ad1b0cb0d5ee7d0975cec9eed2e0b458f765e48609fe78e1b3",
    "constants": "1778442f281311f10ecf7fc12e492a07e311a56036ea03ce4057ecd7e636fd5b",
}


def _src(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def pins() -> dict[str, str]:
    from ai_trader.research.relgap import common as RC
    from ai_trader.research.relgap import data as RDA
    from ai_trader.research.relgap import placebo as RPL
    from ai_trader.research.relgap import stats as RST

    from . import data as DA
    from . import stats as ST

    fns = {"relgap.data.pairs_matrix": RDA.pairs_matrix, "relgap.data.anchors_for": RDA.anchors_for,
           "relgap.data.trailing_median": RDA.trailing_median, "relgap.stats.rr_test": RST.rr_test, "relgap.stats.calib_rule": RST.calib_rule,
           "relgap.placebo.pool": RPL.pool, "relgap.placebo.anchors": RPL.anchors, "relgap.common.releases": RC.releases,
           "relgap.common.baseline_ks": RC.baseline_ks, "relgap.common.et_ms": RC.et_ms, "d2scope.data.day_grid": DA.day_grid,
           "d2scope.data.et_hour_ms": DA.et_hour_ms, "d2scope.later.bybit_matrix": bybit_matrix, "d2scope.later.read": read,
           "d2scope.stats.qmle": ST.qmle}
    from ai_trader.research.d2gate import common as DC

    fns["d2gate.common.baseline_days"] = DC.baseline_days
    fns["d2gate.common.event_days"] = DC.event_days
    out = {k: _src(v) for k, v in sorted(fns.items())}
    out["constants"] = hashlib.sha256(repr((LATER_SYMS, GRID_D0, GRID_D1, MIN_MEETINGS, LATEST_MS, C.RR_H0, C.RR_H1, C.CAP_K, C.MED_WINDOW,
                                            C.MED_MIN, C.N_REF, C.SEED, C.LATER_LO, C.LATER_HI)).encode()).hexdigest()
    return out


def bybit_matrix(as_of: datetime, syms=LATER_SYMS, et_hour: int = 15, lk=None) -> dict:
    """X (n_days x n_syms): r^2 of the Bybit LAST 1h bar opening at et_hour:00 ET on each ET date of the grid; last bar ms."""
    from . import data as DA

    lk = lk or DA._lake()
    days = DA.day_grid(GRID_D0, GRID_D1)
    tm = DA.et_hour_ms(days, et_hour)
    cols, last = [], {}
    for s in syms:
        b = lk.read_asof("bars", as_of, symbols=[s], filters={"venue": "bybit", "freq": "1h", "price_type": "last"},
                         columns=["event_ts", "open", "close", "known_ts"])
        b = b.filter(pl.col("known_ts") < as_of).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
        t = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.log(b["close"].cast(pl.Float64).to_numpy() / b["open"].cast(pl.Float64).to_numpy()) ** 2
        v = np.full(len(days), np.nan)
        if len(t):
            i = np.searchsorted(t, tm)
            ic = np.minimum(i, len(t) - 1)
            hit = (i < len(t)) & (t[ic] == tm)
            v = np.where(hit, r2[ic], np.nan)
            v = np.where(np.isfinite(v), v, np.nan)
        cols.append(v)
        last[s] = int(t[-1]) if len(t) else None
    return {"days": days, "pos": {d: i for i, d in enumerate(days)}, "syms": list(syms), "X": np.column_stack(cols), "last_ms": last}


def read(allow_changed: bool = False, now: datetime | None = None, lk=None) -> dict:
    from ai_trader.research.relgap import data as RDA
    from ai_trader.research.relgap import placebo as RPL
    from ai_trader.research.relgap import stats as RST

    now = now or datetime.now(UTC)
    if now < READ_FROM:
        raise SystemExit(f"REP-D2FOMC-1H-L: refuses before {READ_FROM.isoformat()}")
    C.gate()
    changed = [k for k, v in pins().items() if PINS.get(k) != v]
    if changed and not allow_changed:
        raise SystemExit(f"REP-D2FOMC-1H-L: pinned sources changed {changed} (use --allow-changed to read and record deviations)")
    M = bybit_matrix(now, lk=lk)
    if (M["last_ms"].get("BTCUSDT") or 0) < LATEST_MS:
        out = {"verdict": "inconclusive", "run": False, "why": "data-failed: BTCUSDT has no bar opening on or after 2027-12-30", "changed_pins": changed}
        C.save("later_read.json", out)
        return out
    fomc = C.releases(("fomc",))
    evd = C.event_days()
    fod = set(fomc["ds"].to_list())
    allrel = C.releases(("cpi", "nfp", "fomc"))
    excl = np.array([d in fod for d in M["days"]])
    med = RDA.trailing_median(M["X"], excl, C.MED_WINDOW, C.MED_MIN)
    an = RDA.anchors_for(fomc, evd, C.LATER_LO, C.LATER_HI)
    pm = RDA.pairs_matrix(M["X"], M["pos"], an, None, None, med, C.CAP_K)
    r = RST.rr_test(pm["N"], pm["D"], C.RR_H0, C.RR_H1, C.N_BOOT, C.SEED + 1600, min_rel=MIN_MEETINGS, pairs=pm["pairs"])
    days_ok = [d for d in M["days"] if np.isfinite(M["X"][M["pos"][d]]).any()]
    pool = RPL.pool(days_ok, set(allrel["ds"].to_list()), evd, nyse_only=False)
    if r.get("rr") is not None:
        ref = RPL.rr_stats(M["X"], M["pos"], an, pool, evd, (C.RR_H0,), C.N_REF, C.SEED + 1500, None, None, med, C.CAP_K)["stats"][C.RR_H0]
        cr = RST.calib_rule(r["rr"], ref, r["rr"] >= C.RR_H1)
        r.update({k: v for k, v in cr.items() if k not in ("pass", "fail", "verdict")})
        r.update({"pass": cr["pass"], "fail": cr["fail"], "verdict": cr["verdict"]})
    r["run"] = True
    r["changed_pins"] = changed
    r["meetings"] = [a[1] for a in an]
    C.save("later_read.json", r)
    return r


def record(reg_commit: str) -> None:
    r = C.load("later_read.json")
    C.record("REP-D2FOMC-1H-L", "clean_holdout", r["verdict"], {"registered": reg_commit, **r, "prior": C.PRIOR["REP-D2FOMC-1H-L"],
                                                                "deviation_changed_pins": r.get("changed_pins")},
             note=f"D2SCOPE later read REP-D2FOMC-1H-L: {r['verdict']}; RR {r.get('rr')} p_cal {r.get('p_cal')}",
             data="data/research/d2scope/later_read.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "read":
        print(read(allow_changed="--allow-changed" in a))
    elif a and a[0] == "record":
        record(a[1])
