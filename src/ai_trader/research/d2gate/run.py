"""D2GATE run (block D2GATE in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless every
data/research/d2gate/premise_<step>.json exists with all its checks passed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2gate.run [build] [stats]

build: per coin (the 19 verdict coins and BTC), the bins at offsets [-30, +180) min of every eligible release day and its 8
baseline days, with the LM jump flag and the coin's own replayed D3 state -> data/research/d2gate/bins.parquet.
stats: AUD-D2-TAIL (pooled, target window), AUD-D2-TAIL-FOMC / -0830 (kinds), AUD-D2-TAIL-UNC (bins where the coin's own D3
state is ok and not elevated, on both day types) per segment, and the arms -> res_d2gate.json.
"""

from __future__ import annotations

import gc
import sys

import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

PREMISE = ("comparator", "lm", "counts", "sanity", "power")


def rb1() -> None:
    bad = []
    for p in PREMISE:
        if not C.exists(f"premise_{p}.json"):
            bad.append(f"{p}: missing")
            continue
        ch = C.load(f"premise_{p}.json").get("checks", {})
        bad += [f"{p}.{k}" for k, v in ch.items() if not v]
    if bad:
        raise SystemExit(f"RB-1: premise checks not all passed: {bad}")


def build() -> pl.DataFrame:
    from ai_trader.research.repl2 import d3bn

    from .premise import coins

    rb1()
    e = C.events()
    evd = C.event_days()
    rel = e.filter((pl.col("release_ms") >= C.SEG["IS"][0]) & (pl.col("release_ms") < C.BN_END))
    rall = d3bn.releases_ms()
    parts = []
    for s in coins():
        ca = DA.coin_arrays(s)
        tab, _ = DA.coin_table(ca, rel, evd, with_y=True, with_state=True, releases_all=rall)
        del ca
        if tab.height:
            parts.append(tab.select("symbol", "release_ms", "kind", "k", "off_min", "bin_ms", "ok", "y", "d3_ratio", "d3_ok", "d3_el", "d3_y"))
        C.log("build", s, tab.height)
    B = pl.concat(parts)
    B.write_parquet(C.guard(C.OUT / "bins.parquet"), compression="zstd")
    return B


def btc_state_flags(B: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.live import gates as G

    bs = pl.read_parquet(C.BTC_STATE).select("bin_ms", (pl.col("b_ok") & (pl.col("b_ratio") >= G.THRESHOLD)).alias("btc_el"), pl.col("b_ok").alias("btc_ok"))
    return B.join(bs, on="bin_ms", how="left")


def seg_filter(ps: pl.DataFrame, s: str) -> pl.DataFrame:
    a, b = C.SEG[s]
    return ps.filter((pl.col("release_ms") >= a) & (pl.col("release_ms") < b))


def stats() -> dict:
    from ai_trader.live import gates as G

    from .premise import verdict_coins

    rb1()
    # memory (deviation logged 2026-12-29, implementation only): the first run hit the 800 MB cap inside stats, so the
    # bins are read with the columns used, strings as categoricals, and arms below run on the segment's rows only
    pl.enable_string_cache()
    cols = ["symbol", "release_ms", "kind", "k", "off_min", "bin_ms", "ok", "y", "d3_ok", "d3_el", "d3_y"]
    B = pl.read_parquet(C.OUT / "bins.parquet", columns=cols).with_columns(pl.col("symbol").cast(pl.Categorical),
                                                                          pl.col("kind").cast(pl.Categorical))
    # the y flag of a bin must agree with the window replay's own flag wherever the state exists (same definition)
    chk = B.filter(pl.col("d3_ok").is_not_null() & pl.col("ok") & pl.col("d3_ok")).select("y", "d3_y")
    agree = float((chk["y"] == chk["d3_y"]).mean()) if chk.height else None
    del chk
    B = btc_state_flags(B.drop("d3_y"))
    vc = verdict_coins()
    V = B.filter(pl.col("symbol").cast(pl.String).is_in(vc))
    base = ST.pair_sums(V, *C.TARGET)
    elig = base.filter((pl.col("N") >= C.MIN_N_REL) & (pl.col("M") >= C.MIN_N_BASE)).select("symbol", "release_ms")

    def ps_of(tab: pl.DataFrame, lo: int, hi: int, extra=None) -> pl.DataFrame:
        return ST.pair_sums(tab, lo, hi, extra).join(elig, on=["symbol", "release_ms"], how="semi")

    VA = V
    res: dict = {"y_vs_window_flag_agreement": agree, "verdict_coins": vc, "segments": {}}
    unc = pl.col("d3_ok").fill_null(False) & ~pl.col("d3_el").fill_null(True)
    BA = B
    for s in ("IS", "HO"):
        a_, b_ = C.SEG[s]
        V = VA.filter((pl.col("release_ms") >= a_) & (pl.col("release_ms") < b_))
        B = BA.filter((pl.col("release_ms") >= a_) & (pl.col("release_ms") < b_))
        gc.collect()
        P = seg_filter(ps_of(V, *C.TARGET), s)
        R: dict = {"primary": ST.rule(P)}
        R["fomc"] = ST.rule(P.filter(pl.col("kind") == "fomc"))
        R["0830"] = ST.rule(P.filter(pl.col("kind").is_in(["cpi", "nfp"])))
        R["unc"] = ST.rule(seg_filter(ps_of(V, *C.TARGET, unc), s))
        # ---- arms (reported, own labels, not the verdict)
        arms: dict = {}
        arms["d2_window_positive_control"] = ST.rule(seg_filter(ps_of(V, *C.D2_WIN), s), n_boot=2000, with_glm=False)
        arms["late_90_150"] = ST.rule(seg_filter(ps_of(V, *C.LATE), s), n_boot=2000, with_glm=False)
        arms["cpi"] = ST.rule(P.filter(pl.col("kind") == "cpi"), n_boot=2000, with_glm=False)
        arms["nfp"] = ST.rule(P.filter(pl.col("kind") == "nfp"), n_boot=2000, with_glm=False)
        prof = []
        for lo, hi in zip(C.PROFILE_EDGES[:-1], C.PROFILE_EDGES[1:], strict=True):
            r = ST.rule(seg_filter(ps_of(V, lo, hi), s), n_boot=1000, with_glm=False)
            prof.append({"lo": lo, "hi": hi, "rr": r["rr"], "lb95": r["lb95"], "ub95": r["ub95"], "J": r["J"], "B": r["B"]})
        arms["profile"] = prof
        bt = B.filter(pl.col("symbol") == G.PROXY)
        bps = seg_filter(ST.eligible(ST.pair_sums(bt, *C.TARGET)), s)
        arms["btc"] = ST.rule(bps, n_boot=2000, with_glm=False)
        per = []
        for sym in vc:
            q = P.filter(pl.col("symbol") == sym)
            if q.height:
                per.append({"symbol": sym, "pairs": q.height, "J": float(q["J"].sum()), "B": float(q["B"].sum()),
                            "rr": ST.rr_of(q["J"], q["N"], q["B"], q["M"])})
        arms["per_coin"] = per
        # D3 coverage of the target bins: share elevated (own state; BTC state) on release vs baseline days
        q = seg_filter(V.filter((pl.col("off_min") >= C.TARGET[0]) & (pl.col("off_min") < C.TARGET[1]) & pl.col("ok"))
                       .join(elig, on=["symbol", "release_ms"], how="semi"), s)
        cov = {}
        for lab, cond in (("release_day", pl.col("k") == 0), ("baseline", pl.col("k") > 0)):
            g = q.filter(cond)
            go = g.filter(pl.col("d3_ok").fill_null(False))
            gb = g.filter(pl.col("btc_ok").fill_null(False))
            cov[lab] = {"bins": g.height, "own_state_ok": go.height, "own_elevated_share": float(go["d3_el"].mean()) if go.height else None,
                        "btc_state_ok": gb.height, "btc_elevated_share": float(gb["btc_el"].mean()) if gb.height else None,
                        "jumps": float(g["y"].sum()), "jumps_in_own_elevated": float(go.filter(pl.col("d3_el"))["y"].sum()) if go.height else None}
        rd = cov["release_day"]
        cov["release_day_jumps_covered_by_own_d3"] = (rd["jumps_in_own_elevated"] / rd["jumps"]) if rd["jumps"] else None
        arms["d3_coverage"] = cov
        R["arms"] = arms
        res["segments"][s] = R
        C.log(s, "primary", {k: R["primary"][k] for k in ("rr", "lb95", "ub95", "p", "pass", "fail")})
    C.save("res_d2gate.json", res)
    return res


if __name__ == "__main__":
    steps = sys.argv[1:] or ["build", "stats"]
    for st in steps:
        globals()[st]()
