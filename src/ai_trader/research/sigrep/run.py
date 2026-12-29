"""SIGREP tests (registered block SIGREP; run only after the registration commit and the premise outputs).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name sigrep_<part> -- \
        .venv/Scripts/python.exe -m ai_trader.research.sigrep.run hod4|hodx|reg|px10

Each part writes data/research/sigrep/res_<part>.json. RB-1: refuses to start unless premise_repro.json and premise_pit.json
exist with every check passed.
"""

from __future__ import annotations

import sys
from datetime import date

import polars as pl

from ai_trader.research.sigrep import common as C
from ai_trader.research.sigrep import data as D
from ai_trader.research.sigrep import hod as HD
from ai_trader.research.sigrep import px10 as PX
from ai_trader.research.sigrep import reg as RG

HOURS4 = [0, 4, 8, 12, 16, 20]
HOURS1 = list(range(24))
BAR4, PEAK4 = 0.08, (8, 12)
BARX, PEAKX = 0.05, (10, 11, 12, 13, 14)
MAT_X = 0.10                                   # MRA-SIG-2-HOD's materiality bar (reported)
ETH17 = (C.ms(2017, 8, 17), C.ms(2020, 3, 25))  # Binance lake ETHUSDT, before the first Bybit bar (BTCUSDT 2020-03-25)
DERIBIT = ("BTC-PERPETUAL", "ETH-PERPETUAL")
DERIBIT_END = C.ms(2026, 10, 10)


def rb1() -> None:
    for name in ("premise_repro.json", "premise_pit.json"):
        if not C.exists(name) or not C.load(name).get("all_pass"):
            raise SystemExit(f"RB-1: {name} missing or not all checks passed")


def _hod_arm(parts: dict, hours: list[int], bar: float, peak: tuple, sym_boot=None) -> dict:
    S, N, days, syms = HD.dense(parts, hours)
    if N.sum() == 0:
        return {"empty": True}
    st = HD.hod_stat(S, N, hours, sym_boot=sym_boot)
    return HD.slim(st) | {"rule": HD.rule(st, bar, peak), "boot_spread_q": [float(x) for x in __import__("numpy").quantile(st["boot"], [0.05, 0.5, 0.95])]}


def hod4() -> dict:
    end_by = int(C.BYBIT_AS_OF.timestamp() * 1000)
    win = {"bybit": {"IS": (C.BY_IS_START, C.CUT), "HO": (C.CUT, end_by)}, "binance": {"IS": (C.BN_IS_START, C.CUT), "HO": (C.CUT, C.BN_END)}}
    parts = {a: {s: {} for s in ("IS", "HO")} for a in win}
    for sym in C.UNIVERSE_L:
        f1, f4 = D.lake(sym, "1h"), D.lake(sym, "4h")
        o = HD.origins(f1, f4)
        for s, (lo, hi) in win["bybit"].items():
            parts["bybit"][s][sym] = HD.sparse_cells(o, lo, hi)
    for i, sym in enumerate(C.bn_symbols()):
        f1, f4 = D.bn_1h(sym), D.bn_4h(sym)
        if f1.height == 0 or f4.height == 0:
            continue
        o = HD.origins(f1, f4)
        for s, (lo, hi) in win["binance"].items():
            parts["binance"][s][sym] = HD.sparse_cells(o, lo, hi)
        if i % 30 == 0:
            C.log("hod4", i, sym)
    return {a: {s: _hod_arm(parts[a][s], HOURS4, BAR4, PEAK4) for s in ("IS", "HO")} for a in win}


def hodx() -> dict:
    out: dict = {}
    parts = {"IS": {}, "HO": {}}
    for i, sym in enumerate(C.bn_symbols()):
        f1 = D.bn_1h(sym)
        if f1.height == 0:
            continue
        o = HD.origins(f1)
        parts["IS"][sym] = HD.sparse_cells(o, C.BN_IS_START, C.CUT)
        parts["HO"][sym] = HD.sparse_cells(o, C.CUT, C.BN_END)
        if i % 30 == 0:
            C.log("hodx", i, sym)
    out["binance"] = {s: _hod_arm(parts[s], HOURS1, BARX, PEAKX) for s in ("IS", "HO")}
    f = D.lake("ETHUSDT", "1h", venue="binance")
    o = HD.origins(f)
    out["eth_2017_2020"] = {"IS": _hod_arm({"ETHUSDT": HD.sparse_cells(o, *ETH17)}, HOURS1, BARX, PEAKX, sym_boot=False)}
    dp = {"IS": {}, "HO": {}}
    for sym in DERIBIT:
        o = HD.origins(D.lake(sym, "1h", venue="deribit"))
        dp["IS"][sym] = HD.sparse_cells(o, 0, C.CUT)
        dp["HO"][sym] = HD.sparse_cells(o, C.CUT, DERIBIT_END)
    out["deribit"] = {s: _hod_arm(dp[s], HOURS1, BARX, PEAKX, sym_boot=False) for s in ("IS", "HO")}
    return out


def reg() -> dict:
    out: dict = {}
    bn = []
    for i, sym in enumerate(C.bn_symbols()):
        f1, f4 = D.bn_1h(sym), D.bn_4h(sym)
        j = RG.pair_labels(f1, f4, sym)
        if j.height:
            bn.append(j.drop("d1", "d4").with_columns(pl.col("c1").cast(pl.Categorical), pl.col("c4").cast(pl.Categorical)))
        if i % 30 == 0:
            C.log("reg", i, sym)
    bn = pl.concat(bn)
    tf = pl.concat([j for sym in C.TRADFI if (j := RG.pair_labels(D.lake(sym, "1h"), D.lake_4h_from_1h(sym), sym)).height])
    by = pl.concat([RG.pair_labels(D.lake(sym, "1h"), D.lake(sym, "4h"), sym) for sym in C.UNIVERSE_L])
    for arm, df, is0 in (("binance", bn, C.REG_IS_START), ("tradfi", tf, 0)):
        out[arm] = {}
        for s in ("IS", "HO"):
            d = RG.segment(df, s, is0, C.BN_END if arm == "binance" else None)
            st = RG.share(d)
            out[arm][s] = {k: v for k, v in st.items() if k != "by_state"}
            out[arm][s]["r9_4_given_1"] = RG.prop_ci(d, "r9_4_given_1")
            out[arm][s]["r9_1_given_4"] = RG.prop_ci(d, "r9_1_given_4")
    out["tradfi"]["crosstab"] = {s: RG.crosstab(RG.segment(tf, s, 0)) for s in ("IS", "HO")}
    out["bybit_L_r9"] = {s: {"r9_4_given_1": RG.prop_ci(RG.segment(by, s, 0), "r9_4_given_1"), "r9_1_given_4": RG.prop_ci(RG.segment(by, s, 0), "r9_1_given_4")}
                         for s in ("IS", "HO")}
    return out


def px10() -> dict:
    bn = []
    for i, sym in enumerate(C.bn_symbols()):
        f1 = D.bn_1h(sym)
        if f1.height < 24 * 30:
            continue
        e = PX.to_frame([r for r in PX.pivot_events_pool(f1, sym) if r["kind"] != "mirror"])
        if e.height:
            bn.append(e)
        if i % 30 == 0:
            C.log("px10", i, sym)
    bn = pl.concat(bn, how="diagonal_relaxed")
    out = {"binance": {}}
    for s, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        e = bn.filter(pl.col("seg") == seg)
        out["binance"][s] = {"4h": PX.arm_stat(e, 4), "12h": PX.arm_stat(e, 12)}
        out["binance"][s]["rule"] = PX.rule(out["binance"][s]["4h"])
    by = []
    for sym in C.bybit_crypto_symbols():
        f = D.lake(sym, "1h")
        if f.height < 24 * 3:
            continue
        e = PX.to_frame([r for r in PX.pivot_events_pool(f, sym, first_day=date(2026, 11, 28)) if r["kind"] != "mirror"])
        if e.height:
            by.append(e)
    by = pl.concat(by, how="diagonal_relaxed")
    out["bybit_post"] = {"4h": PX.arm_stat(by, 4), "12h": PX.arm_stat(by, 12)}
    out["bybit_post"]["rule"] = PX.rule(out["bybit_post"]["4h"])
    return out


def main(argv: list[str]) -> None:
    rb1()
    for part in argv:
        C.log("== run", part)
        C.save(f"res_{part}.json", globals()[part]())
        C.log("saved", part)


if __name__ == "__main__":
    main(sys.argv[1:])
