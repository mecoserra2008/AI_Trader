"""EXECCOST runs (registered block EXECCOST). Every run refuses to start before premise.json has all_pass (RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name execcost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.execcost.run pass1|pass2|pass3|stats

pass1  flow_3s linear (every symbol) and spot (20 books), one UTC day partition at a time at AS_OF, EXStream with H-AS1's
       horizons and the seven DECAY horizons (carry 1,800): data/research/execcost/run_as1h_{linear,spot}.parquet.
pass2  per COSTAUD peg symbol from COSTAUD's c3 cache (costaud.measure.load_sym): the base peg (equal to the stored rows),
       post-fill markouts at 30 / 60 / 300 s, the 30 s delayed peg (same deadline) and the delayed peg with a full window:
       data/research/execcost/pegx.parquet.
pass3  flow_1m linear, one UTC day partition at a time: the 1-minute AS1 per symbol-day (Stream1m with markouts) and the
       1-minute RV4 arm on the 20 perp / spot pairs: data/research/execcost/onem_symday.parquet, rv4_1m_events.parquet.
stats  the registered statistics: data/research/execcost/res.json.
"""

from __future__ import annotations

import json
import sys
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.execcost import common as C
from ai_trader.research.execcost import premise as P


# ============================================================================ pass 1
def pass1() -> dict:
    C.gate()
    syms = P.peg_symbols()
    stl = C.EXStream(C.AS_H, C.DECAY_H, C.H_MAX_RUN, keep=syms)
    sts = C.EXStream(C.AS_H, C.DECAY_H, C.H_MAX_RUN)
    P.lake_pass(stl, sts)
    Hl, Hs = stl.table(), sts.table()
    Hl.write_parquet(C.guard(C.OUT / "run_as1h_linear.parquet"), compression="zstd", compression_level=19)
    Hs.write_parquet(C.guard(C.OUT / "run_as1h_spot.parquet"), compression="zstd", compression_level=19)
    E = pl.read_parquet(C.OUT / "events_peg_symbols.parquet")
    same = 0
    for s in syms:
        g, sg = stl.events_of(s)
        e = E.filter(pl.col("symbol") == s)
        same += int(len(g) == e.height and np.array_equal(g, e["g"].to_numpy().astype(np.int64)) and np.array_equal(sg, e["sign"].to_numpy()))
    Pl = pl.read_parquet(C.OUT / "premise_as1h_linear.parquet")
    j = Pl.join(Hl.select(["symbol", "hour", "n"] + [f"s{h}" for h in C.AS_H]), on=["symbol", "hour"], how="left", suffix="_r")
    eq = bool(j["n_r"].null_count() == 0 and (j["n"] == j["n_r"]).all()
              and all(np.allclose(j[f"s{h}"].to_numpy(), j[f"s{h}_r"].to_numpy(), atol=1e-9) for h in C.AS_H))
    out = {"symbol_hours_linear": Hl.height, "symbol_hours_spot": Hs.height, "peg_symbols_events_equal_premise": [same, len(syms)],
           "own_horizon_sums_equal_premise": eq}
    C.save("pass1.json", out)
    return out


# ============================================================================ pass 2
def pass2() -> dict:
    from ai_trader.research.costaud import measure as M

    C.gate()
    inst = M.instruments()
    T = P.taker_meta()
    rows, bad = [], []
    for sym in P.peg_symbols():
        St = pl.read_parquet(C.CA / "meas" / "full" / "peg" / f"{sym}.parquet", columns=["i", "side", "filled", "w", "cost"])
        a, dec, tick, q, fg = P.peg_inputs(sym, inst, T)
        b = C.peg_sim(a, dec, tick, q, fg, marks=C.MARK_C)
        d = C.peg_sim(a, dec, tick, q, fg, skip=C.DELAY_C)
        dw = C.peg_sim(a, dec, tick, q, fg, skip=C.DELAY_C, W=C.PEG_W + C.DELAY_C)
        if not (np.array_equal(b["i"], St["i"].to_numpy()) and np.array_equal(b["w"], St["w"].to_numpy()) and P._same(b["cost"], St["cost"].to_numpy())):
            bad.append(sym)
        rows.append(pl.DataFrame({"symbol": sym, "i": b["i"], "side": b["side"], "filled": b["filled"], "w": b["w"], "cost": b["cost"],
                                  **{f"mark{h}": b[f"mark{h}"] for h in C.MARK_C},
                                  "filled_d": d["filled"], "w_d": d["w"], "cost_d": d["cost"], "filled_dw": dw["filled"], "cost_dw": dw["cost"]}))
        del a
        C.log("pass2", sym)
    X = pl.concat(rows)
    X.write_parquet(C.guard(C.OUT / "pegx.parquet"), compression="zstd", compression_level=19)
    out = {"rows": X.height, "symbols": len(rows), "base_unequal_stored": bad}
    C.save("pass2.json", out)
    return out


# ============================================================================ pass 3
def pass3() -> dict:
    from ai_trader.research.microrep import flow as F
    from ai_trader.research.untested2 import flow3s as U

    C.gate()
    lk = F.lake()
    st = P.Stream1m(marks=True)
    perp: dict = {s: [] for s in U.PERPS}
    spot: dict = {s: [] for s in U.SPOT}
    for day in P.days():
        one = P._day1m(lk, day, "linear")
        for sym, a in one.items():
            st.step(sym, day, a)
        for sym in st.tracked - set(one):
            st.step(sym, day, None)
        st.tracked |= set(one)
        sp = P._day1m(lk, day, "spot", U.SPOT)
        for book, dct, src in ((U.PERPS, perp, one), (U.SPOT, spot, sp)):
            for s in book:
                a = src.get(s)
                lm = C.as1_inputs(a["mid"], a["ofi"], a["cov"])[0] if a is not None else np.full(1440, np.nan)
                dct[s].append(lm)
        C.log("pass3 day", day.date(), len(one), len(sp))
    st.flush_all(C.END)
    T = st.counts_table()
    T.write_parquet(C.guard(C.OUT / "onem_symday.parquet"))
    t_ms = C.ms(C.START) + C.MIN * np.arange(1440 * len(P.days()), dtype=np.int64)
    from ai_trader.research.microrep.common import rv4_events

    ev = []
    for s in U.SPOT:
        bs = np.concatenate(perp[U.PERP_OF[s]]) - np.concatenate(spot[s])
        for e in rv4_events(t_ms, bs, 1440, 720, 60, 60):
            ev.append(e | {"pair": s})
    E = pl.DataFrame(ev)
    E.write_parquet(C.guard(C.OUT / "rv4_1m_events.parquet"))
    out = {"symbol_days": T.height, "rv4_events": E.height}
    C.save("pass3.json", out)
    return out


# ============================================================================ statistics
def _parts_lower(df, y, flag, gkey, seed, h0=C.H0_PEG, mat=C.MAT_PEG) -> dict:
    out = {}
    for i, p in enumerate(("A", "B")):
        g = df.filter(pl.col("part") == p)
        s, h, na, no = C.within_parts(g[y].to_numpy(), g[flag].to_numpy(), g[gkey].to_numpy())
        r = C.test_lower(s, h, h0, mat, seed=seed + i)
        r.update(symbol_days=len(h), n_flag=int(na.sum()), n_other=int(no.sum()), symbols=int(g["symbol"].n_unique()))
        out[p] = r
    return out


def _parts_upper(df, y, flag, gkey, seed, h0=0.0, mat=0.3) -> dict:
    out = {}
    for i, p in enumerate(("A", "B")):
        g = df.filter(pl.col("part") == p)
        s, h, na, no = C.within_parts(g[y].to_numpy(), g[flag].to_numpy(), g[gkey].to_numpy())
        r = C.test_upper(s, h, h0, mat, seed=seed + i)
        r.update(symbol_days=len(h), n_flag=int(na.sum()), n_other=int(no.sum()))
        out[p] = r
    return out


def _raw_diff(df, y, flag, gkey, seed) -> dict:
    """Ideation's analytic form without fixed effects: mean(y | flag) - mean(y | other), symbol-day cluster bootstrap."""
    out = {}
    for i, p in enumerate(("A", "B")):
        g = df.filter((pl.col("part") == p) & pl.col(y).is_finite())
        a = g.group_by(gkey).agg(pl.col(y).filter(pl.col(flag)).sum().alias("sa"), pl.col(flag).sum().alias("na"),
                                 pl.col(y).filter(~pl.col(flag)).sum().alias("so"), (~pl.col(flag)).sum().alias("no"))
        sa, na, so, no = (a[c].to_numpy().astype(float) for c in ("sa", "na", "so", "no"))
        if na.sum() == 0 or no.sum() == 0:
            out[p] = {"diff": None}
            continue
        rng = np.random.default_rng(seed + i)
        G = len(sa)
        dr = []
        for _ in range(C.N_BOOT):
            k = rng.integers(0, G, G)
            if na[k].sum() > 0 and no[k].sum() > 0:
                dr.append(sa[k].sum() / na[k].sum() - so[k].sum() / no[k].sum())
        out[p] = {"diff": float(sa.sum() / na.sum() - so.sum() / no.sum()), "lb95": float(np.percentile(dr, 5)), "ub95": float(np.percentile(dr, 95)),
                  "mean_flag": float(sa.sum() / na.sum()), "mean_other": float(so.sum() / no.sum()), "n_flag": int(na.sum()), "n_other": int(no.sum())}
    return out


def _decisive(parts: dict, key: str) -> float | None:
    v = [parts[p].get(key) for p in ("A", "B")]
    return None if any(x is None for x in v) else float(max(v))


def peg_frame() -> pl.DataFrame:
    fl = pl.read_parquet(C.OUT / "peg_flags.parquet")
    X = pl.read_parquet(C.OUT / "pegx.parquet")
    F = fl.join(X.drop("filled", "w"), on=["symbol", "i", "side"], how="inner")
    return F.with_columns((pl.col("symbol") + "|" + pl.col("day").cast(pl.Utf8)).alias("sd"))


def pegfill(F: pl.DataFrame) -> dict:
    cr = F.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0) & pl.col("filled"))
    res = {"primary": _parts_lower(cr, "mark60", "fill_adv", "sd", C.SEED)}
    v, seg = C.overall(res["primary"])
    res.update(verdict=v, segment_verdicts=seg, pass_=all(res["primary"][p]["pass"] for p in "AB"), contra=any(res["primary"][p]["contra"] for p in "AB"),
               decisive_p=_decisive(res["primary"], "p_ge_h0"), decisive_p_analytic=_decisive(res["primary"], "p_ge_h0_analytic"))
    tiers = {}
    for k, name in enumerate(C.TIER_NAMES):
        t = _parts_lower(cr.filter(pl.col("tier") == k), "mark60", "fill_adv", "sd", C.SEED + 100 * (k + 1))
        tv, tseg = C.overall(t)
        tiers[name] = {"parts": t, "verdict": tv, "segments": tseg, "decisive_p": _decisive(t, "p_ge_h0")}
    ht = C.holm({k: v["decisive_p"] for k, v in tiers.items()})
    for k in tiers:
        tiers[k]["holm"] = ht[k]
        tiers[k]["passes_after_holm"] = bool(tiers[k]["verdict"] == "supports" and ht[k] is not None and ht[k] < 0.05)
    res["tiers"] = tiers
    res["arms"] = {f"h{h}": _parts_lower(cr, f"mark{h}", "fill_adv", "sd", C.SEED + 7 + h) for h in (30, 300)}
    nonadv = cr.filter(~pl.col("fill_adv"))
    res["arms"]["supportive_vs_neither_h60"] = _parts_upper(nonadv, "mark60", "fill_sup", "sd", C.SEED + 11, 0.0, 0.3)
    strict = cr.filter(pl.col("fill_adv_strict") | ~pl.col("fill_adv"))
    res["arms"]["strictly_before_h60"] = _parts_lower(strict, "mark60", "fill_adv_strict", "sd", C.SEED + 13)
    res["arms"]["raw_difference_h60"] = _raw_diff(cr, "mark60", "fill_adv", "sd", C.SEED + 17)
    share, cost, hs = {}, {}, {}
    for p in "AB":
        g = cr.filter((pl.col("part") == p) & pl.col("mark60").is_finite())
        sh = float(g["fill_adv"].mean())
        D = res["primary"][p]["mean"]
        share[p] = sh
        cost[p] = sh * D if D is not None else None
        hs[p] = {}
        for k, name in enumerate(C.TIER_NAMES):
            gt = g.filter(pl.col("tier") == k)
            Dk = tiers[name]["parts"][p]["mean"]
            med_hs = float((gt["spread_dec"] / 2).median()) if gt.height else None
            hs[p][name] = {"D": Dk, "median_half_spread_bp": med_hs, "D_over_half_spread": (Dk / med_hs) if (Dk is not None and med_hs) else None,
                           "share_fill_adv": float(gt["fill_adv"].mean()) if gt.height else None}
    res["share_fill_adv"] = share
    res["cost_per_average_fill_bp"] = cost
    res["material"] = {p: bool((cost[p] is not None and abs(cost[p]) >= 0.1 and cost[p] < 0) or (res["primary"][p]["mean"] is not None and res["primary"][p]["mean"] <= -0.3)) for p in "AB"}
    res["half_spread_share_by_tier"] = hs
    tf = F.filter((pl.col("cls") == "tradfi") & pl.col("stype").is_in(["stock", "ETF"]) & pl.col("filled"))
    res["arms"]["tradfi_stock_etf_h60"] = _parts_lower(tf, "mark60", "fill_adv", "sd", C.SEED + 19) if tf.height else None
    return res


def delay(F: pl.DataFrame) -> dict:
    F = F.with_columns((pl.col("cost") - pl.col("cost_d")).alias("sav"), (pl.col("cost") - pl.col("cost_dw")).alias("sav_w"))

    def parts(df, col, seed, mat=C.MAT_DELAY):
        out = {}
        for i, p in enumerate(("A", "B")):
            g = df.filter((pl.col("part") == p) & pl.col(col).is_finite())
            sd = g.group_by("sd").agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
            r = C.test_upper(sd["s"].to_numpy(), sd["n"].to_numpy(), 0.0, mat, seed=seed + i)
            r.update(decisions=g.height, symbol_days=sd.height, symbols=int(g["symbol"].n_unique()),
                     fill_rate_base=float(g["filled"].mean()) if g.height else None, fill_rate_delayed=float(g["filled_d"].mean()) if g.height else None)
            out[p] = r
        return out

    cr = F.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
    aff = cr.filter(pl.col("dec_adv"))
    res = {"primary": parts(aff, "sav", C.SEED + 31)}
    allm = {}
    for p in "AB":
        g = cr.filter((pl.col("part") == p) & pl.col("cost").is_finite())
        tot = g.filter(pl.col("dec_adv") & pl.col("sav").is_finite())["sav"].sum()
        allm[p] = {"all_decision_mean_saving_bp": float(tot / g.height) if g.height else None, "decisions": g.height,
                   "affected_share": float(g["dec_adv"].mean()) if g.height else None}
    res["all_decisions"] = allm
    ok = {p: bool(res["primary"][p]["pass"] and (allm[p]["all_decision_mean_saving_bp"] or 0) >= 0) for p in "AB"}
    seg = {p: ("supports" if ok[p] else "contradicts" if res["primary"][p]["contra"] else "inconclusive") for p in "AB"}
    v = "supports" if all(x == "supports" for x in seg.values()) else "contradicts" if any(x == "contradicts" for x in seg.values()) else "inconclusive"
    res.update(verdict=v, segment_verdicts=seg, pass_=all(ok.values()), contra=any(res["primary"][p]["contra"] for p in "AB"),
               decisive_p=_decisive(res["primary"], "p_le_h0"), decisive_p_analytic=_decisive(res["primary"], "p_le_h0_analytic"))
    res["arms"] = {"full_window": parts(aff, "sav_w", C.SEED + 37),
                   "by_tier": {name: parts(aff.filter(pl.col("tier") == k), "sav", C.SEED + 41 + k) for k, name in enumerate(C.TIER_NAMES)},
                   "supportive_decisions": parts(cr.filter(pl.col("dec_sup")), "sav", C.SEED + 47)}
    tf = F.filter((pl.col("cls") == "tradfi") & pl.col("stype").is_in(["stock", "ETF"]) & pl.col("dec_adv"))
    res["arms"]["tradfi_stock_etf"] = parts(tf, "sav", C.SEED + 53) if tf.height else None
    return res


def _symday_S(H: pl.DataFrame) -> pl.DataFrame:
    hs = list(C.DECAY_H)
    return (H.with_columns((pl.col("hour") * C.H1 // C.DAY).alias("dd"))
            .group_by(["symbol", "dd"]).agg([pl.col("nc").sum()] + [pl.col(f"sc{h}").sum() for h in hs])
            .filter(pl.col("nc") > 0).sort(["symbol", "dd"]))


def _decay_book(H: pl.DataFrame, seed: int) -> dict:
    hs = list(C.DECAY_H)
    G = _symday_S(H)
    G = G.with_columns(pl.Series("part", C.part_of_ms(G["dd"].to_numpy() * C.DAY)))
    out = {}
    for i, p in enumerate(("A", "B")):
        g = G.filter(pl.col("part") == p)
        S = np.column_stack([g[f"sc{h}"].to_numpy() for h in hs]) if g.height else np.zeros((0, len(hs)))
        r = C.decay_test(S, g["nc"].to_numpy(), hs, seed=seed + i)
        r.update(symbols=int(g["symbol"].n_unique()), symbol_days=g.height)
        out[p] = r
    v, seg = C.overall(out)
    return {"parts": out, "verdict": v, "segments": seg, "pass_": all(out[p]["pass"] for p in "AB"), "contra": any(out[p]["contra"] for p in "AB"),
            "decisive_p": _decisive(out, "p_ge_h0"), "decisive_p_analytic": _decisive(out, "p_ge_h0_analytic")}


def decay() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    Hl = pl.read_parquet(C.OUT / "run_as1h_linear.parquet")
    Hs = pl.read_parquet(C.OUT / "run_as1h_spot.parquet")
    types = P.symbol_types()
    res = _decay_book(Hl.filter(pl.col("symbol").is_in(U.PERPS)), C.SEED + 61)
    T = pl.read_parquet(C.MR / "tiers.parquet").select("symbol", "day", "tier")
    Hd = Hl.with_columns(pl.from_epoch(pl.col("hour") * C.H1 // 1000, time_unit="s").dt.date().cast(pl.Utf8).alias("day")).join(T, on=["symbol", "day"], how="left")
    crypto = [s for s, t in types.items() if t == "" and s not in U.PERPS]
    arms = {"mid": _decay_book(Hd.filter(pl.col("symbol").is_in(crypto) & (pl.col("tier") == 1)).drop("day", "tier"), C.SEED + 71),
            "illiquid": _decay_book(Hd.filter(pl.col("symbol").is_in(crypto) & (pl.col("tier") == 2)).drop("day", "tier"), C.SEED + 73),
            "spot": _decay_book(Hs, C.SEED + 79),
            "tradfi_stock_etf": _decay_book(Hl.filter(pl.col("symbol").is_in([s for s, t in types.items() if t in ("stock", "ETF")])), C.SEED + 83)}
    ha = C.holm({k: v["decisive_p"] for k, v in arms.items()})
    for k in arms:
        arms[k]["holm_arms"] = ha[k]
    res["arms"] = arms
    return res


def onem() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    types = P.symbol_types()
    crypto = [s for s, t in types.items() if t == ""]
    Hl = pl.read_parquet(C.OUT / "run_as1h_linear.parquet").filter(pl.col("symbol").is_in(crypto))
    S3 = Hl.with_columns((pl.col("hour") * C.H1 // C.DAY).alias("day")).group_by(["symbol", "day"]).agg(
        pl.col("nv30").sum(), pl.col("s30").sum(), pl.col("nv60").sum(), pl.col("s60").sum())
    O = pl.read_parquet(C.OUT / "onem_symday.parquet").filter(pl.col("symbol").is_in(crypto))
    J = S3.join(O, on=["symbol", "day"], how="inner").filter((pl.col("nv30") >= C.MIN_EV3) & (pl.col("n1") >= C.MIN_EV1))
    J = J.with_columns(pl.Series("part", C.part_of_ms(J["day"].to_numpy() * C.DAY)))
    res, arm = {}, {}
    for i, p in enumerate(("A", "B")):
        g = J.filter(pl.col("part") == p)
        m3, m1 = (g["s30"] / g["nv30"]).to_numpy(), (g["s1"] / g["n1"]).to_numpy()
        res[p] = C.onem_test(g["day"].to_numpy(), m3, m1, g["s30"].to_numpy(), g["nv30"].to_numpy(), g["s1"].to_numpy(), g["n1"].to_numpy(), seed=C.SEED + 91 + i)
        res[p]["symbols"] = int(g["symbol"].n_unique())
        g6 = g.filter(pl.col("nv60") >= C.MIN_EV3)
        arm[p] = C.onem_test(g6["day"].to_numpy(), (g6["s60"] / g6["nv60"]).to_numpy(), (g6["s1"] / g6["n1"]).to_numpy(), g6["s60"].to_numpy(), g6["nv60"].to_numpy(),
                             g6["s1"].to_numpy(), g6["n1"].to_numpy(), seed=C.SEED + 95 + i)
    v, seg = C.overall(res)
    out = {"parts": res, "verdict": v, "segments": seg, "pass_": all(res[p]["pass"] for p in "AB"), "contra": any(res[p]["contra"] for p in "AB"),
           "decisive_p": _decisive(res, "p_le_rho_min"), "decisive_p_analytic": _decisive(res, "p_le_rho_min_analytic_fisher"),
           "arm_h60": arm, "gate": {"min_events_3s": C.MIN_EV3, "min_events_1m": C.MIN_EV1, "symbol_days_gated": J.height,
                                    "symbol_days_joined": S3.join(O, on=["symbol", "day"], how="inner").height}}
    E = pl.read_parquet(C.OUT / "rv4_1m_events.parquet")
    E = E.with_columns(pl.Series("part", C.part_of_ms(E["ms"].to_numpy())))
    rv = {}
    for p in ("A", "B"):
        g = E.filter(pl.col("part") == p).group_by("pair").agg(pl.col("R").median().alias("med"), pl.len().alias("n")).filter(pl.col("n") >= 10)
        rv[p] = {"n_pairs": g.height, "median_over_pairs": float(g["med"].median()) if g.height else None, "n_events": int(E.filter(pl.col("part") == p).height),
                 "h_rv4_3s_published": {"A": 0.84874, "B": 0.88410}[p]}
    out["rv4_1m_arm"] = rv
    return out


def stats() -> dict:
    C.gate()
    F = peg_frame()
    out = {"MEC-AS1-PEGFILL": pegfill(F), "MON-AS1-DELAY": delay(F), "MEC-AS1-DECAY": decay(), "MEC-AS1-1M": onem()}
    C.save("res.json", out)
    return out


def brief(r: dict) -> dict:
    o = {}
    for k, v in r.items():
        o[k] = {"verdict": v.get("verdict"), "segments": v.get("segment_verdicts") or v.get("segments"), "decisive_p": v.get("decisive_p"),
                "decisive_p_analytic": v.get("decisive_p_analytic")}
    return o


if __name__ == "__main__":
    fn = {"pass1": pass1, "pass2": pass2, "pass3": pass3}
    if sys.argv[1] in fn:
        print(json.dumps(C.jsonable(fn[sys.argv[1]]()), indent=1)[:4000])
    else:
        print(json.dumps(C.jsonable(brief(stats())), indent=1))
