"""REP-AS1-SPOT (primary) and REP-AS1-MID: H-AS1's frozen markout (AS1Stream, equal to untested2.flow3s.as1 on its own
sample: premise c / d) on the 20 Bybit spot books and on the mid / illiquid crypto perps outside the 20 Tier-A perps.

Pass 1 (`run spot|linear`): flow_3s one UTC day partition at a time through Lake.read_asof at AS_OF, 2026-11-07 .. 12-28,
every candle scored once; output data/research/microrep/as1_<book>.parquet (per symbol-hour sums). Linear: every symbol
whose latest instruments symbol_type is '' (plain crypto) outside untested2.flow3s.PERPS; tiers are applied per symbol-day
from tiers.parquet (premise e) at the statistics step.
Pass 2 (`stats`): per part (A < 2026-12-03 <= B), the event-level mean 30 s markout (bp, signed by the OFI direction) over
events with a valid markout; symbol-day cluster bootstrap (2,000 draws) and CR1 analytic companion; registered rules.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name microrep --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.microrep.as1rep run spot|run linear|stats
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.microrep import common as C
from ai_trader.research.microrep import flow as F


def run(book: str) -> dict:
    from ai_trader.research.untested2 import flow3s as U

    C.gate()
    lk = F.lake()
    if book == "spot":
        cat = "spot"

        def want(_d):
            return U.SPOT
    else:
        cat = "linear"
        types = pl.read_parquet(C.OUT / "tiers.parquet").select("symbol", "symbol_type").unique("symbol")
        crypto = set(types.filter(pl.col("symbol_type") == "")["symbol"].to_list()) - set(U.PERPS)

        def want(d):
            return sorted(s for s in F.day_symbols(lk, d, "linear") if s in crypto)
    cache: dict = {}

    def src(d):
        syms = want(d)
        cache[d] = syms
        yield from F.read_day(lk, d, cat, syms)

    H = F.run_as1(src, lambda d: cache.get(d) or want(d), F.days(), C.END)
    H.write_parquet(C.guard(C.OUT / f"as1_{book}.parquet"))
    return {"book": book, "symbol_hours": H.height, "symbols": int(H["symbol"].n_unique()) if H.height else 0, "events": int(H["n"].sum()) if H.height else 0}


def _clusters(H: pl.DataFrame, h: int) -> pl.DataFrame:
    return C.symday(H, h)


def _parts(G: pl.DataFrame, h0: float, material: float, seed: int) -> dict:
    out = {}
    for i, p in enumerate(("A", "B")):
        g = G.filter(pl.col("part") == p)
        r = C.seg_test(g["s"].to_numpy(), g["n"].to_numpy(), h0, material, seed=seed + i)
        r["symbols"] = int(g["symbol"].n_unique())
        r["symbol_days"] = g.height
        r["events"] = int(g["n_events"].sum())
        out[p] = r
    return out


def _per_symbol(G: pl.DataFrame) -> dict:
    out = {}
    for (sym,), g in G.group_by(["symbol"], maintain_order=True):
        c = C.cr1_ratio(g["s"].to_numpy(), g["n"].to_numpy())
        out[sym] = {"mean": c["mean"], "t": (c["mean"] / c["se"]) if c["se"] else None, "days": c["G"], "events": int(g["n"].sum())}
    return out


def book_stats(H: pl.DataFrame, h0: float, material: float, seed: int) -> dict:
    res = {}
    for h in (30, 60, 300):
        G = _clusters(H, h)
        res[f"h{h}"] = _parts(G, h0, material if h == 30 else h0, seed + h)
    G30 = _clusters(H, 30)
    v, seg = C.overall(res["h30"])
    res.update(verdict=v, segment_verdicts=seg, pass_=all(res["h30"][p]["pass"] for p in ("A", "B")),
               contra=any(res["h30"][p]["contra"] for p in ("A", "B")),
               decisive_p=max(res["h30"][p]["p_gt"] for p in ("A", "B")), decisive_p_analytic=max(res["h30"][p]["p_gt_analytic"] for p in ("A", "B")),
               parent_statistic=C.parent_stat(H), per_symbol=_per_symbol(G30),
               n_symbols_t_gt2=sum(1 for x in _per_symbol(G30).values() if x["t"] is not None and x["t"] > 2),
               n_symbols_t_lt_m2=sum(1 for x in _per_symbol(G30).values() if x["t"] is not None and x["t"] < -2))
    return res


def with_tiers(H: pl.DataFrame) -> pl.DataFrame:
    T = pl.read_parquet(C.OUT / "tiers.parquet").select("symbol", "day", "tier")
    H = H.with_columns(pl.from_epoch(pl.col("hour") * C.H1 // 1000, time_unit="s").dt.date().cast(pl.Utf8).alias("day"))
    return H.join(T, on=["symbol", "day"], how="left").drop("day")


def stats() -> dict:
    C.gate()
    out = {}
    Hs = pl.read_parquet(C.OUT / "as1_spot.parquet")
    out["REP-AS1-SPOT"] = book_stats(Hs, 0.0, C.MATERIAL_SPOT_BP, C.SEED)
    Hl = with_tiers(pl.read_parquet(C.OUT / "as1_linear.parquet"))
    tiers = {}
    for name, code in (("mid", 1), ("illiquid", 2), ("liquid_nonTierA", 0)):
        sub = Hl.filter(pl.col("tier") == code).drop("tier")
        tiers[name] = book_stats(sub, 0.0, 0.0, C.SEED + 1000 * (code + 1)) if sub.height else {"verdict": "inconclusive", "empty": True}
    untiered = Hl.filter(pl.col("tier").is_null() | (pl.col("tier") == -1))
    hp = C.holm({"mid": tiers["mid"].get("decisive_p"), "illiquid": tiers["illiquid"].get("decisive_p")})
    hpa = C.holm({"mid": tiers["mid"].get("decisive_p_analytic"), "illiquid": tiers["illiquid"].get("decisive_p_analytic")})
    m = tiers["mid"]
    out["REP-AS1-MID"] = {k: m[k] for k in ("verdict", "segment_verdicts", "pass_", "contra", "decisive_p", "decisive_p_analytic")} | {
        "mid": m, "illiquid_arm": tiers["illiquid"], "liquid_nonTierA_descriptive": tiers["liquid_nonTierA"],
        "holm_tiers": hp, "holm_tiers_analytic": hpa,
        "illiquid_arm_passes_after_holm": bool(tiers["illiquid"].get("pass_") and hp["illiquid"] is not None and hp["illiquid"] < 0.05),
        "untiered_events_excluded": int(untiered["n"].sum()), "untiered_symbol_hours": untiered.height}
    C.save("res_as1.json", out)
    return out


def brief(r: dict) -> dict:
    def seg(x):
        return {p: {k: x["h30"][p].get(k) for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "p_lt_mat", "symbols", "symbol_days", "events")} for p in ("A", "B")}
    o = {"REP-AS1-SPOT": {"verdict": r["REP-AS1-SPOT"]["verdict"], "h30": seg(r["REP-AS1-SPOT"])},
         "REP-AS1-MID": {"verdict": r["REP-AS1-MID"]["verdict"], "mid_h30": seg(r["REP-AS1-MID"]["mid"])}}
    if not r["REP-AS1-MID"]["illiquid_arm"].get("empty"):
        o["REP-AS1-MID"]["illiquid_h30"] = seg(r["REP-AS1-MID"]["illiquid_arm"])
    return o


if __name__ == "__main__":
    if sys.argv[1] == "run":
        print(json.dumps(run(sys.argv[2])))
    else:
        print(json.dumps(C.jsonable(brief(stats())), indent=1)[:6000])
