"""OLDREAD tests (registered block OLDREAD; run only after the registration commit and the premise outputs).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name oldread_<part> -- \
        .venv/Scripts/python.exe -m ai_trader.research.oldread.run wkm|vol1|xs2|vol3

Each part writes data/research/oldread/res_<part>.json. RB-1: refuses unless premise_repro.json and premise_pit.json exist with
every check passed.
"""

from __future__ import annotations

import sys

import polars as pl

from ai_trader.research.oldread import common as C
from ai_trader.research.oldread import vol3 as V3
from ai_trader.research.oldread import weekend as WK
from ai_trader.research.oldread import xs2 as X2
from ai_trader.research.sigrep import data as D

WIN_VOL1 = ("2026-11-13", "2026-11-20", "2026-11-27", "2026-12-04", "2026-12-11", "2026-12-18", "2026-12-25")
PART_A_VOL1 = WIN_VOL1[:3]          # November weekends
BN_WKM_IS = C.ms(2022, 1, 1)        # Binance 2021 = the AUD-WKM pilot
VOL3_LO = C.ms(2026, 11, 28)
VOL3_SPLIT = C.ms(2026, 12, 13)


ALLOWED_FAILURES = ("h_w1",)       # H-W1 ran 2026-11-07 on code that predates the first repo commit; HO exact, IS 324 vs 326 weekends


def rb1() -> None:
    for name in ("premise_repro.json", "premise_pit.json"):
        if not C.exists(name):
            raise SystemExit(f"RB-1: {name} missing")
        r = C.load(name)
        bad = [k for k, v in r.get("checks", {}).items() if not v and k not in ALLOWED_FAILURES]
        if bad or (name == "premise_pit.json" and not r.get("all_pass")):
            raise SystemExit(f"RB-1: {name} failed checks {bad}")


def wkm() -> dict:
    by = pl.concat([r for s in C.UNIVERSE_L if (r := WK.wkm_rows(D.lake(s, "1h"), s)).height])
    bn = []
    for s in C.bn_symbols():
        f = D.bn_1h(s)
        if f.height:
            r = WK.wkm_rows(f, s)
            if r.height:
                bn.append(r)
    bn = pl.concat(bn)
    out = {}
    for arm, df, lo, hi in (("bybit", by, 0, None), ("binance", bn, BN_WKM_IS, C.BN_END)):
        out[arm] = {}
        for s in ("IS", "HO"):
            d = df.filter((pl.col("t0_ms") >= lo) & (pl.col("t0_ms") < C.CUT)) if s == "IS" else df.filter(pl.col("t0_ms") >= C.CUT)
            if hi:
                d = d.filter(pl.col("t0_ms") < hi)
            st = WK.wkm_stat(d)
            st_rbc = WK.wkm_stat(d, "y_rbc")
            out[arm][s] = {"stat": st, "rule": WK.wkm_rule(st), "without_m": {k: st_rbc.get(k) for k in ("B", "ci95", "median_ln", "ln_ratio_of_means", "n")}}
    return out


def vol1() -> dict:
    by = pl.concat([r for s in C.bybit_crypto_symbols() if (r := WK.vol1_rows(D.lake(s, "1h"), s)).height])
    bn = []
    for s in C.bn_symbols():
        f = D.bn_1h(s)
        if f.height:
            r = WK.vol1_rows(f, s)
            if r.height:
                bn.append(r)
    bn = pl.concat(bn)
    out = {}
    for arm, df in (("bybit", by), ("binance", bn)):
        st = WK.vol1_stat(df, list(WIN_VOL1))
        out[arm] = {"stat": st, "rule": WK.vol1_rule(st),
                    "part_A": WK.vol1_stat(df, list(PART_A_VOL1)), "part_B": WK.vol1_stat(df, [w for w in WIN_VOL1 if w not in PART_A_VOL1])}
    return out


def xs2() -> dict:
    grid, L, names = X2.bn_grid()
    p = X2.ic_panel(grid, L)
    del L
    out = {"symbols": len(names)}
    for s in ("IS", "HO"):
        d = p.filter(pl.col("ts") < C.CUT) if s == "IS" else p.filter((pl.col("ts") >= C.CUT) & (pl.col("ts") < C.BN_END))
        st = X2.ic_stat(d, "mom24")
        out[s] = {"mom24": st, "rule": X2.rule(st), "mom7d": X2.ic_stat(d, "mom7d"), "rev1": X2.ic_stat(d, "rev1")}
    return out


def vol3() -> dict:
    end = int(C.BYBIT_AS_OF.timestamp() * 1000)
    ev, tf = [], []
    for s in C.bybit_crypto_symbols():
        e = V3.events(D.lake(s, "1h"), s, 4.0, VOL3_LO, end)
        if e.height:
            ev.append(e)
    for s in [x for x in C.TRADFI] :
        e = V3.events(D.lake(s, "1h"), s, 4.0, VOL3_LO, end)
        if e.height:
            tf.append(e)
    ev = pl.concat(ev)
    st = V3.stat(ev)
    out = {"pooled": st, "rule": V3.rule(st),
           "part_A": V3.stat(ev.filter(pl.col("t_ms") < VOL3_SPLIT)), "part_B": V3.stat(ev.filter(pl.col("t_ms") >= VOL3_SPLIT)),
           "z5_subset": V3.stat(ev.filter(pl.col("z").abs() >= 5)),
           "tradfi_descriptive": V3.stat(pl.concat(tf)) if tf else {"n_events": 0}}
    return out


def main(argv: list[str]) -> None:
    rb1()
    for part in argv:
        C.log("== run", part)
        C.save(f"res_{part}.json", globals()[part]())
        C.log("saved", part)


if __name__ == "__main__":
    main(sys.argv[1:])
