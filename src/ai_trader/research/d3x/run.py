"""D3X runs (after registration). RB-1: refuses unless every premise part passed and the ids are registered.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name d3x_<step> --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.d3x.run coins [i0 i1] | stats

coins: per universe coin, core.coin_bins (outcome on) -> day sums in data/research/d3x/coin/<sym>.parquet and <sym>_own.parquet
       (a coin whose files exist is skipped, so the pass can resume).
stats: the registered statistics per segment (IS, HO) and the descriptive 2021 arm -> res_d3x.json.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.live import gates as G
from ai_trader.research.d3x import common as C
from ai_trader.research.d3x import core as K
from ai_trader.research.d3x import premise as P
from ai_trader.research.repl2 import d3bn

IDS = ("D-D3X-0", "H-REP-D3PX-BN", "H-REP-D3PX-BN-CAL", "H-REP-D3PX-BN-RR", "H-REP-D3PX-BN-LIQ")


def require() -> None:
    from ai_trader.research.hypotheses import registry

    P.gate()
    miss = [i for i in IDS if i not in registry()]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def coins(i0: int = 0, i1: int | None = None) -> None:
    require()
    btc = pl.read_parquet(C.OUT / "btc_state.parquet")
    tc = pl.read_parquet(C.OUT / "terciles.parquet")
    rel = K.releases()
    uni = C.universe()[i0:i1]
    for s in uni:
        fa, fb = C.COIN / f"{s}.parquet", C.COIN / f"{s}_own.parquet"
        if fa.is_file() and fb.is_file():
            continue
        p = K.coin_bins(s, btc, rel, tc, outcome=True)
        a, b = K.day_sums(p, s)
        a.write_parquet(C.guard(fa))
        b.write_parquet(C.guard(fb))
        C.log(s, p.height)
        del p, a, b


def load_sums() -> tuple[pl.DataFrame, pl.DataFrame]:
    uni = C.universe()
    a = pl.concat([pl.read_parquet(C.COIN / f"{s}.parquet") for s in uni if (C.COIN / f"{s}.parquet").is_file()], how="vertical_relaxed")
    b = pl.concat([pl.read_parquet(C.COIN / f"{s}_own.parquet") for s in uni if (C.COIN / f"{s}_own.parquet").is_file()], how="vertical_relaxed")
    return a, b


def _days(q: pl.DataFrame, cond, y: str = "y", m: str = "mu") -> pl.DataFrame:
    return q.filter(cond).group_by("day").agg(pl.col(y).sum().alias("a"), pl.col(m).sum().alias("b")).sort("day")


def rr_stats(q: pl.DataFrame, el: str) -> dict:
    """RR = (sum y / sum mu | el) / (sum y / sum mu | not el), day-cluster bootstrap over days holding any ok bin."""
    d = (q.group_by("day").agg(pl.col("y").filter(pl.col(el)).sum().alias("ye"), pl.col("mu").filter(pl.col(el)).sum().alias("me"),
                               pl.col("y").filter(~pl.col(el)).sum().alias("yn"), pl.col("mu").filter(~pl.col(el)).sum().alias("mn")).sort("day"))
    ye, me, yn, mn = (d[c].to_numpy().astype(float) for c in ("ye", "me", "yn", "mn"))
    if me.sum() <= 0 or mn.sum() <= 0 or yn.sum() <= 0:
        return {"rr": None, "pass": False, "fail": False, "p": 1.0}
    rr = (ye.sum() / me.sum()) / (yn.sum() / mn.sum())
    dr = C.boot_rr(ye, me, yn, mn)
    dr = dr[np.isfinite(dr)]
    lb, ub = float(np.quantile(dr, 0.05)), float(np.quantile(dr, 0.95))
    an = C.delta_rr(ye, me, yn, mn)
    return {"rr": float(rr), "lb95": lb, "ub95": ub, "p": float((1 + np.sum(dr <= 1.0)) / (len(dr) + 1)), "p_opp": float((1 + np.sum(dr >= 1.0)) / (len(dr) + 1)),
            "days": int(len(d)), "rate_el": float(ye.sum() / me.sum()), "rate_ne": float(yn.sum() / mn.sum()), "jumps_el": int(ye.sum()),
            "jumps_ne": int(yn.sum()), "pass": bool(lb > 1.0), "fail": bool(ub < 1.0), "analytic": an}


def seg_block(A: pl.DataFrame, Bo: pl.DataFrame, lo: int, hi: int) -> dict:
    q = A.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
    si = K.as_seg_input(q)
    prim = d3bn.seg_stats(si, lo, hi)
    el = _days(q, pl.col("el_b"))
    prim["analytic"] = {"vs1": C.delta_ratio(el["a"].to_numpy(), el["b"].to_numpy(), 1.0),
                        "vs_threshold": C.delta_ratio(el["a"].to_numpy(), el["b"].to_numpy(), G.THRESHOLD)}
    cl = _days(q, pl.col("el_b"), m="lam_b")
    cal_an = C.delta_ratio(cl["a"].to_numpy(), cl["b"].to_numpy(), 1.0)
    rr = rr_stats(q, "el_b")
    bot = q.filter(pl.col("terc") == 0)
    liq = d3bn.seg_stats(K.as_seg_input(bot), lo, hi) if bot.height else {"ratio_el": None, "pass": False, "fail_up": False, "p_le1": 1.0}
    eb = _days(bot, pl.col("el_b")) if bot.height else None
    liq["analytic"] = C.delta_ratio(eb["a"].to_numpy(), eb["b"].to_numpy(), 1.0) if eb is not None and eb.height else {"p_gt": None}
    terc = {}
    for t in (0, 1, 2):
        g = q.filter(pl.col("terc") == t)
        e = g.filter(pl.col("el_b"))
        terc[str(t)] = {"ratio_el": float(e["y"].sum() / e["mu"].sum()) if e["mu"].sum() > 0 else None, "jumps_el": int(e["y"].sum()),
                        "rr": rr_stats(g, "el_b").get("rr") if g.height else None, "coins_months": int(g.select("symbol").n_unique())}
    nt = q.filter(pl.col("terc").is_null())
    terc["none"] = {"jumps": int(nt["y"].sum()), "bins": int(nt["n"].sum())}
    # descriptive: the coin's OWN state (as REPL-2 for pool coins) beside BTC's fallback state
    ob = Bo.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
    own = {}
    for nm, cond in (("own_el", pl.col("el_own")), ("btc_el", pl.col("el_b")), ("btc_el_own_not", pl.col("el_b") & ~pl.col("el_own")),
                     ("own_el_btc_not", pl.col("el_own") & ~pl.col("el_b")), ("both_el", pl.col("el_b") & pl.col("el_own")),
                     ("neither", ~pl.col("el_b") & ~pl.col("el_own"))):
        g = ob.filter(cond)
        own[nm] = {"bins": int(g["n"].sum()), "jumps": int(g["y"].sum()), "ratio": float(g["y"].sum() / g["mu"].sum()) if g["mu"].sum() > 0 else None}
    own["rr_own"] = rr_stats(ob, "el_own").get("rr")
    own["cal_own"] = float(ob.filter(pl.col("el_own"))["y"].sum() / ob.filter(pl.col("el_own"))["lam_own"].sum()) if ob.filter(pl.col("el_own")).height else None
    own["share_own_el_given_btc_el"] = own["both_el"]["bins"] / max(own["btc_el"]["bins"], 1)
    return {"primary": prim, "cal_analytic": cal_an, "rr": rr, "liq_bottom": liq, "terciles": terc, "own_state": own,
            "coins": int(q["symbol"].n_unique())}


def stats() -> dict:
    require()
    A, Bo = load_sums()
    res = {"computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION, "threshold": G.THRESHOLD, "coins_with_files": int(A["symbol"].n_unique())}
    for nm, (lo, hi) in (("IS", C.SEG["IS"]), ("HO", C.SEG["HO"]), ("R21", C.R21)):
        res[nm] = seg_block(A, Bo, lo, hi)
        C.log(nm, json.dumps(C.jsonable({k: res[nm]["primary"].get(k) for k in ("ratio_el", "lb95", "ub95", "jumps_el", "cal", "cal_ub95")})))
    C.save("res_d3x.json", res)
    return res


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "coins":
        a = [int(x) for x in sys.argv[2:4]]
        coins(*a)
    elif k == "stats":
        stats()
    else:
        raise SystemExit(k)
