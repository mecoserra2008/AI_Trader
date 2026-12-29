"""LIQCOST registered statistics (block LIQCOST in research/hypotheses.yaml). Light.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name liqcost_run --"
    LIQCOST_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqcost.run [stopslip|pegcost|lqpx]

RB-1: refuses unless premise.gate() passes and every LIQCOST id is in the registry (LIQCOST_REGISTRY patches it in memory
when the working tree lags origin). Writes res_<id>.json. The bootstrap helpers below are also used by the premise pilot on
placebo labels.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

IDS = ("D-LIQCOST-0", "MEC-LQ-STOPSLIP", "MEC-LQ-PEGCOST", "MEC-LQPX")


# ============================================================================ estimators (pure; unit-tested)
def boot_ratio(s: np.ndarray, inside: np.ndarray, days: np.ndarray, B: int = C.N_BOOT, seed: int = C.SEED) -> np.ndarray:
    s, inside = np.asarray(s, float), np.asarray(inside, bool)
    return np.array([C.ratio_q99(s[i], inside[i]) for i in C.day_draw_index(days, B, seed)], float)


def tier_matched_diff(cost: np.ndarray, post: np.ndarray, tier: np.ndarray) -> float:
    """sum_k w_k (mean cost | post, tier k - mean cost | other, tier k), w_k = post rows of tier k / post rows over the tiers
    that have both post and other rows; NaN if none."""
    cost, post, tier = np.asarray(cost, float), np.asarray(post, bool), np.asarray(tier)
    num, den = 0.0, 0
    for k in np.unique(tier):
        m = tier == k
        a, b = cost[m & post], cost[m & ~post]
        if len(a) and len(b):
            num += len(a) * (a.mean() - b.mean())
            den += len(a)
    return num / den if den else float("nan")


def boot_diff(cost, post, tier, days, B: int = C.N_BOOT, seed: int = C.SEED) -> np.ndarray:
    cost, post, tier = np.asarray(cost, float), np.asarray(post, bool), np.asarray(tier)
    return np.array([tier_matched_diff(cost[i], post[i], tier[i]) for i in C.day_draw_index(days, B, seed)], float)


def boot_median(x: np.ndarray, days: np.ndarray, B: int = C.N_BOOT, seed: int = C.SEED) -> np.ndarray:
    x = np.asarray(x, float)
    return np.array([float(np.median(x[i])) for i in C.day_draw_index(days, B, seed)], float)


# ============================================================================ registry / RB-1
def registry() -> dict:
    import yaml

    from ai_trader.research import hypotheses as H

    env = os.environ.get("LIQCOST_REGISTRY")
    if env:
        reg = yaml.safe_load(open(env, encoding="utf-8").read())["hypotheses"]
        H.registry = lambda: reg          # in-memory patch only; research/hypotheses.yaml is not touched
        return reg
    return H.registry()


def require() -> None:
    from . import premise as P

    P.gate()
    reg = registry()
    miss = [i for i in IDS if i not in reg]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def _stamp() -> dict:
    return {"computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION, "as_of": C.iso(C.AS_OF)}


# ============================================================================ MEC-LQ-STOPSLIP
def _stop_cell(g: pl.DataFrame, seed: int) -> dict:
    from ai_trader.research.stoptape import common as ST

    ins = (g["lab"] == "in").to_numpy()
    s = g["S"].to_numpy()
    dd = g["dayi"].to_numpy()
    n_in, d_in = int(ins.sum()), int(len(np.unique(dd[ins]))) if ins.any() else 0
    r = {"n_in": n_in, "n_out": int((~ins).sum()), "days_in": d_in, "days": int(len(np.unique(dd)))}
    r["gate_ok"] = n_in >= C.MIN_IN_EVENTS and d_in >= C.MIN_IN_DAYS
    r["p99_in"], r["p99_out"] = C.q99(s[ins]), C.q99(s[~ins])
    r["ratio"] = C.ratio_q99(s, ins)
    if not r["gate_ok"]:
        r.update({"pass": False, "fail": False, "p": 1.0, "p_contra": 1.0, "p_an": 1.0})
        return r
    dr = boot_ratio(s, ins, dd, C.N_BOOT, seed)
    r["lb95"], r["ub95"] = C.q05_q95(dr)
    r["p"] = C.p_gt(dr, 1.0)
    r["p_contra"] = C.p_lt(dr, C.STOP_CONTRA)
    r["pass"] = bool(r["lb95"] is not None and r["lb95"] > 1.0 and r["ratio"] >= C.STOP_RATIO)
    r["fail"] = bool(r["ub95"] is not None and r["ub95"] < C.STOP_CONTRA)
    wi, wo = ST.woodruff(s[ins], dd[ins]), ST.woodruff(s[~ins], dd[~ins])
    se_ln = math.sqrt((wi["se_q"] / wi["point"]) ** 2 + (wo["se_q"] / wo["point"]) ** 2) if wi["point"] and wo["point"] and wi["se_q"] is not None else None
    r["analytic"] = {"woodruff_in": wi, "woodruff_out": wo, "ln_ratio": math.log(r["ratio"]) if r["ratio"] > 0 else None, "se_ln": se_ln}
    r["p_an"] = C.norm_p_upper(r["analytic"]["ln_ratio"], se_ln, 0.0)
    # descriptive: the inside tail against the budget grid (STOPTAPE's rule on the inside events alone)
    di = np.array([C.q99(s[ins][i]) for i in C.day_draw_index(dd[ins], C.N_BOOT, seed + 7)], float)
    r["p99_in_band"] = C.q05_q95(di)
    r["share_in_gt"] = {str(int(b)): float((s[ins] > b).mean()) for b in C.GRID}
    r["share_out_gt"] = {str(int(b)): float((s[~ins] > b).mean()) for b in C.GRID}
    return r


def stopslip() -> dict:
    from ai_trader.research.stoptape import common as ST

    U = pl.read_parquet(C.OUT / D.STOPF)
    out = {"stamp": _stamp(), "tiers": {}}
    for t, nm, off in ((C.MID, "mid", 0), (C.ILL, "illiquid", 10)):
        tt = {}
        for j, p in enumerate(C.PARTS):
            g = U.filter((pl.col("tier") == t) & (pl.col("part") == p) & pl.col("lab").is_in(["in", "out"]))
            c = _stop_cell(g, C.SEED + off + j)
            # sensitivity (registered, reported): one event per (symbol, trigger second), its worst S
            gd = (g.with_columns((pl.col("t_trig") // 1000).alias("sec")).group_by("symbol", "sec")
                  .agg(pl.col("S").max(), pl.col("lab").first(), pl.col("dayi").first()))
            insd = (gd["lab"] == "in").to_numpy()
            c["dedup"] = {"n_in": int(insd.sum()), "n_out": int((~insd).sum()), "ratio": C.ratio_q99(gd["S"].to_numpy(), insd),
                          "p99_in": C.q99(gd["S"].to_numpy()[insd]), "p99_out": C.q99(gd["S"].to_numpy()[~insd])}
            hi = g.filter(pl.col("lab") == "in")
            c["by_k_p99_in"] = {str(int(k)): C.q99(hi.filter(pl.col("k") == k)["S"].to_numpy()) for k in (1.0, 2.0, 4.0)}
            top = hi.group_by("symbol").len().sort("len", descending=True).head(8)
            c["top_symbols_in"] = [list(x) for x in top.iter_rows()]
            c["top_day_share_in"] = float(hi.group_by("dayi").len()["len"].max() / max(hi.height, 1)) if hi.height else None
            tt[p] = c
            gc.collect()
        tt["budget_rule_inside"] = ST.apply_rule({p: (tt[p].get("p99_in_band") or (None, None))[1] for p in C.PARTS}, None)
        out["tiers"][nm] = tt
    dec = {nm: max(out["tiers"][nm][p]["p"] for p in C.PARTS) for nm in ("mid", "illiquid")}
    dec_an = {nm: max((out["tiers"][nm][p]["p_an"] if out["tiers"][nm][p].get("p_an") is not None else 1.0) for p in C.PARTS) for nm in ("mid", "illiquid")}
    out["decisive"] = dec
    out["decisive_analytic"] = dec_an
    out["holm_tiers"] = C.holm(dec)
    out["holm_tiers_analytic"] = C.holm(dec_an)
    C.save("res_stopslip.json", out)
    return out


# ============================================================================ MEC-LQ-PEGCOST
def pegcost() -> dict:
    U = pl.read_parquet(C.OUT / D.PEGF).filter(pl.col("lab").is_in(["post", "other"]))
    out = {"stamp": _stamp(), "parts": {}}
    for j, p in enumerate(C.PARTS):
        g = U.filter(pl.col("part") == p)
        post = (g["lab"] == "post").to_numpy()
        cost, tier, day = g["cost"].to_numpy(), g["tier"].to_numpy(), g["day"].to_numpy()
        n_post, d_post = int(post.sum()), int(len(np.unique(day[post]))) if post.any() else 0
        r = {"n_post": n_post, "n_other": int((~post).sum()), "days_post": d_post, "days": int(len(np.unique(day)))}
        r["gate_ok"] = n_post >= C.MIN_POST_ROWS and d_post >= C.MIN_POST_DAYS
        r["diff"] = tier_matched_diff(cost, post, tier)
        if r["gate_ok"]:
            dr = boot_diff(cost, post, tier, day, C.N_BOOT, C.SEED + 20 + j)
            r["lb95"], r["ub95"] = C.q05_q95(dr)
            r["p"] = C.p_gt(dr, 0.0)
            r["p_contra"] = C.p_lt(dr, C.PEG_DIFF)
            r["pass"] = bool(r["lb95"] > 0 and r["diff"] >= C.PEG_DIFF)
            r["fail"] = bool(r["ub95"] < C.PEG_DIFF)
            # analytic companion: OLS cost ~ post + tier FE + UTC hour FE, CR1 day clusters
            tiers = sorted(np.unique(tier).tolist())
            hours = g["hour"].to_numpy()
            X = [post.astype(float), np.ones(len(cost))]
            X += [(tier == k).astype(float) for k in tiers[1:]]
            X += [(hours == h).astype(float) for h in range(1, 24)]
            r["analytic"] = C.cluster_ols(cost, np.column_stack(X), day, 0)
            r["p_an"] = r["analytic"]["p_gt0"]
        else:
            r.update({"pass": False, "fail": False, "p": 1.0, "p_contra": 1.0, "p_an": 1.0})
        # descriptive
        by = {}
        for k in np.unique(tier):
            m = tier == k
            a, b = g.filter(pl.Series(m & post)), g.filter(pl.Series(m & ~post))
            by[C.TIER_NAME[int(k)]] = {"n_post": a.height, "n_other": b.height,
                                       "mean_post": float(a["cost"].mean()) if a.height else None, "mean_other": float(b["cost"].mean()) if b.height else None,
                                       "fill_post": float(a["filled"].mean()) if a.height else None, "fill_other": float(b["filled"].mean()) if b.height else None,
                                       "p90_post": float(a["cost"].quantile(0.9)) if a.height else None, "p90_other": float(b["cost"].quantile(0.9)) if b.height else None}
        r["by_tier"] = by
        gp = g.filter(pl.col("lab") == "post")
        if gp.height:
            fade = ((gp["dom"] == "long") & (gp["side"] == 1)) | ((gp["dom"] == "short") & (gp["side"] == -1))
            r["fade_vs_follow"] = {"fade_n": int(fade.sum()), "fade_mean": float(gp.filter(fade)["cost"].mean()) if fade.any() else None,
                                   "follow_n": int((~fade).sum()), "follow_mean": float(gp.filter(~fade)["cost"].mean()) if (~fade).any() else None,
                                   "fade_fill": float(gp.filter(fade)["filled"].mean()) if fade.any() else None,
                                   "follow_fill": float(gp.filter(~fade)["filled"].mean()) if (~fade).any() else None}
        out["parts"][p] = r
    out["decisive"] = max(out["parts"][p]["p"] for p in C.PARTS)
    out["decisive_analytic"] = max((out["parts"][p]["p_an"] if out["parts"][p].get("p_an") is not None else 1.0) for p in C.PARTS)
    C.save("res_pegcost.json", out)
    return out


# ============================================================================ MEC-LQPX
def lqpx() -> dict:
    from ai_trader.research.stoptape import common as ST

    X = pl.read_parquet(C.OUT / D.PXF).filter(pl.col("o").is_finite())
    out = {"stamp": _stamp(), "parts": {}}
    for j, p in enumerate(C.PARTS):
        rp = {}
        for k, (sd, thr) in enumerate((("long", -C.PX_THR), ("short", C.PX_THR))):
            g = X.filter((pl.col("part") == p) & (pl.col("side") == sd))
            o, day = g["o"].to_numpy(), g["day"].to_numpy()
            r = {"n": g.height, "days": int(len(np.unique(day))), "symbols": int(g["symbol"].n_unique()), "median": float(np.median(o)) if len(o) else None}
            r["gate_ok"] = g.height >= C.MIN_PRINTS
            if r["gate_ok"]:
                dr = boot_median(o, day, C.N_BOOT, C.SEED + 40 + 2 * j + k)
                r["lb95"], r["ub95"] = C.q05_q95(dr)
                if sd == "long":
                    r["pass"], r["fail"] = bool(r["ub95"] < thr), bool(r["lb95"] > thr)
                    r["p"] = C.p_lt(dr, thr)
                    a = ST.analytic_q_p(o, day, thr, 0.5)
                    r["p_an"] = a["p_lt"]
                else:
                    r["pass"], r["fail"] = bool(r["lb95"] > thr), bool(r["ub95"] < thr)
                    r["p"] = C.p_gt(dr, thr)
                    a = ST.analytic_q_p(o, day, thr, 0.5)
                    r["p_an"] = a["p_gt"]
                r["analytic"] = a
            else:
                r.update({"pass": False, "fail": False, "p": 1.0, "p_an": 1.0})
            # descriptive
            r["median_pre"] = float(g["o_pre"].median()) if g.height else None
            r["median_post"] = float(g["o_post"].median()) if g.height else None
            r["quantiles"] = {str(q): float(np.quantile(o, q)) for q in (0.05, 0.25, 0.75, 0.95)} if len(o) else None
            ht = g.filter(pl.col("has_trade"))
            r["share_in_traded_range"] = float(ht["in_range"].mean()) if ht.height else None
            r["n_with_trade_candle"] = ht.height
            u = g["usd"].to_numpy()
            r["usd_at_mid_over_usd_at_print"] = float(np.sum(u * np.exp(-o / 1e4)) / np.sum(u)) if len(u) else None
            b = np.digitize(u, [1e3, 1e4, 1e5])
            r["median_by_usd_bucket"] = {lab: {"n": int((b == i).sum()), "median": float(np.median(o[b == i])) if (b == i).any() else None}
                                         for i, lab in enumerate(("<1k", "1k-10k", "10k-100k", ">=100k"))}
            maj = g["symbol"].is_in(["BTCUSDT", "ETHUSDT"]).to_numpy()
            r["median_btc_eth"] = float(np.median(o[maj])) if maj.any() else None
            r["median_other"] = float(np.median(o[~maj])) if (~maj).any() else None
            ps = g.group_by("symbol").agg(pl.len().alias("n"), pl.col("o").median().alias("med")).filter(pl.col("n") >= 50)
            r["per_symbol_median_quantiles"] = {str(q): float(ps["med"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} if ps.height else None
            r["symbols_ge50"] = ps.height
            r["share_symbols_beyond_thr"] = float(((ps["med"] < thr) if sd == "long" else (ps["med"] > thr)).mean()) if ps.height else None
            rp[sd] = r
        rp["pass"] = bool(rp["long"]["pass"] and rp["short"]["pass"])
        rp["fail"] = bool(rp["long"]["fail"] or rp["short"]["fail"])
        rp["p"] = max(rp["long"]["p"], rp["short"]["p"])
        rp["p_an"] = max(rp["long"]["p_an"] if rp["long"]["p_an"] is not None else 1.0, rp["short"]["p_an"] if rp["short"]["p_an"] is not None else 1.0)
        out["parts"][p] = rp
    out["decisive"] = max(out["parts"][p]["p"] for p in C.PARTS)
    out["decisive_analytic"] = max(out["parts"][p]["p_an"] for p in C.PARTS)
    C.save("res_lqpx.json", out)
    return out


STEPS = {"stopslip": stopslip, "pegcost": pegcost, "lqpx": lqpx}


if __name__ == "__main__":
    require()
    for s in sys.argv[1:] or list(STEPS):
        r = STEPS[s]()
        C.log(s, json.dumps({"decisive": r.get("decisive")}))
