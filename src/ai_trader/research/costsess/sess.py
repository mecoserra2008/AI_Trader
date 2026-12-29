"""COST-SESS (COSTSESS primary): do per-symbol taker-cost ranks hold across sessions?

Crypto arm: units = COSTTRT's symbol-tier units (crypto, tier >= 0); session 1 = Asia (UTC [0, 8)), session 2 = US (UTC
[13, 21)). TradFi arm: units = the 37 TradFi perps; session 1 = us_cash, session 2 = off-hours (extended, closed_weekday,
weekend) by costaud.premise.session_of. Value = the unit's mean two-sided taker slip (COSTAUD's `slip`) in the session and
part. Per part (A = November, B = December 1-28), Spearman of session-1 against session-2 unit means over units with at least
MIN decisions in both sessions; symbol bootstrap (2,000).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name costsess --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costsess.sess run
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costsess import common as C

MIN_CRYPTO = 100                                            # decisions per unit, session and part (round 6 universe line)
MIN_TF = 30                                                 # TradFi: set in the premise from counts (D-COSTSESS-P (c))
TAKER_COLS = ["symbol", "t", "i", "tier", "cls", "stype", "slip"]


# ============================================================================ observation tables (no outcome statistic)
def taker_all() -> pl.DataFrame:
    fs = sorted((CA.MEAS / "full" / "taker").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=TAKER_COLS) for f in fs], how="diagonal_relaxed")


def crypto_table(T: pl.DataFrame | None = None) -> pl.DataFrame:
    """Crypto tiered decisions (COSTTRT's taker.parquet rows) with unit, part, day and the crypto session label."""
    T = taker_all() if T is None else T
    d = T.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
    d = d.with_columns((pl.col("symbol") + "|" + pl.col("tier").cast(pl.Utf8)).alias("unit"))
    t = d["t"].to_numpy()
    return d.with_columns(pl.Series("part", C.part_of(t)), pl.Series("sess", C.crypto_session(t)), (pl.col("t") // C.MS_D).alias("day"))


def tf_table(T: pl.DataFrame | None = None) -> pl.DataFrame:
    """TradFi decisions (COSTTRT's tf.parquet rows) with the four-way session, the cash / off label, part and day."""
    T = taker_all() if T is None else T
    d = T.filter(pl.col("cls") == "tradfi")
    t = d["t"].to_numpy()
    s4 = C.tf_session(t)
    return d.with_columns(pl.Series("unit", d["symbol"].to_list()), pl.Series("part", C.part_of(t)), pl.Series("session", s4.astype(str)),
                          pl.Series("sess", C.cash_off(s4).astype(str)), pl.Series("sess_closed", C.cash_off(s4, C.TF_CLOSED).astype(str)),
                          (pl.col("t") // C.MS_D).alias("day"))


def counts(d: pl.DataFrame, s1: str, s2: str, min_n: int, sess_col: str = "sess") -> dict:
    """Eligible units per part (>= min_n decisions with a finite slip in both sessions): counts only."""
    f = d.filter(pl.col("slip").is_not_null() & pl.col("slip").is_not_nan() & pl.col(sess_col).is_in([s1, s2]))
    c = f.group_by("unit", "part", sess_col).agg(pl.len().alias("n"))
    out = {}
    for p in ("A", "B"):
        cp = c.filter(pl.col("part") == p)
        a = set(cp.filter((pl.col(sess_col) == s1) & (pl.col("n") >= min_n))["unit"].to_list())
        b = set(cp.filter((pl.col(sess_col) == s2) & (pl.col("n") >= min_n))["unit"].to_list())
        out[p] = {"units": len(a & b), "units_s1": len(a), "units_s2": len(b),
                  "decisions_s1": int(cp.filter(pl.col(sess_col) == s1)["n"].sum()), "decisions_s2": int(cp.filter(pl.col(sess_col) == s2)["n"].sum())}
    return out


# ============================================================================ per-unit session values
def unit_values(d: pl.DataFrame, part: str, s1: str, s2: str, min_n: int, sess_col: str = "sess", stat: str = "mean") -> pl.DataFrame:
    """unit, x1, x2, n1, n2 (eligible units only) in one part."""
    f = d.filter((pl.col("part") == part) & pl.col("slip").is_not_null() & pl.col("slip").is_not_nan() & pl.col(sess_col).is_in([s1, s2]))
    agg = pl.col("slip").mean() if stat == "mean" else pl.col("slip").median()
    g = f.group_by("unit", sess_col).agg(agg.alias("x"), pl.len().alias("n"))
    a = g.filter(pl.col(sess_col) == s1).select("unit", pl.col("x").alias("x1"), pl.col("n").alias("n1"))
    b = g.filter(pl.col(sess_col) == s2).select("unit", pl.col("x").alias("x2"), pl.col("n").alias("n2"))
    return a.join(b, on="unit").filter((pl.col("n1") >= min_n) & (pl.col("n2") >= min_n)).sort("unit")


def day_boot_rho(d: pl.DataFrame, part: str, s1: str, s2: str, units: list, sess_col: str = "sess", reps: int = C.N_BOOT, seed: int = C.SEED + 7) -> dict:
    """Robustness arm: Spearman of unit means when the part's UTC days are resampled with replacement."""
    f = d.filter((pl.col("part") == part) & pl.col("unit").is_in(units) & pl.col("slip").is_not_null() & pl.col("slip").is_not_nan())
    days = np.unique(f["day"].to_numpy())
    ui = {u: k for k, u in enumerate(units)}
    di = {int(x): j for j, x in enumerate(days)}
    mats = {}
    for s in (s1, s2):
        g = f.filter(pl.col(sess_col) == s).group_by("unit", "day").agg(pl.col("slip").sum().alias("s"), pl.len().alias("n"))
        S = np.zeros((len(units), len(days)))
        N = np.zeros((len(units), len(days)))
        r = np.array([ui[u] for u in g["unit"].to_list()], np.int64)
        c = np.array([di[int(x)] for x in g["day"].to_list()], np.int64)
        np.add.at(S, (r, c), g["s"].to_numpy())
        np.add.at(N, (r, c), g["n"].to_numpy().astype(float))
        mats[s] = (S, N)
    rng = np.random.default_rng(seed)
    out = []
    D = len(days)
    for _ in range(reps):
        m = np.bincount(rng.integers(D, size=D), minlength=D).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            x1 = (mats[s1][0] @ m) / (mats[s1][1] @ m)
            x2 = (mats[s2][0] @ m) / (mats[s2][1] @ m)
        out.append(C.rank_rho(x1, x2))
    out = np.array(out)
    out = out[np.isfinite(out)]
    if len(out) == 0:
        return {"reps": 0}
    return {"reps": int(len(out)), "days": int(D), "p10": float(np.quantile(out, 0.1)), "p95": float(np.quantile(out, 0.95)),
            "p_le03": float((1 + (out <= C.RHO_LOW).sum()) / (1 + len(out)))}


def level_ratio(v: pl.DataFrame, reps: int = C.N_BOOT, seed: int = C.SEED + 9) -> dict:
    """Median over units of ln(x2 / x1) (units with both values > 0), unit bootstrap 5-95 % band (reported arm)."""
    x1, x2 = v["x1"].to_numpy(), v["x2"].to_numpy()
    ok = (x1 > 0) & (x2 > 0)
    lr = np.log(x2[ok] / x1[ok])
    if len(lr) < 3:
        return {"units": int(len(lr)), "median_ln": None}
    rng = np.random.default_rng(seed)
    dr = np.array([np.median(lr[rng.integers(len(lr), size=len(lr))]) for _ in range(reps)])
    return {"units": int(len(lr)), "median_ln": float(np.median(lr)), "ratio": float(np.exp(np.median(lr))),
            "lb95": float(np.exp(np.percentile(dr, 5))), "ub95": float(np.exp(np.percentile(dr, 95))),
            "share_x2_gt_x1": float((lr > 0).mean()), "pooled_mean_x1": float(np.mean(x1)), "pooled_mean_x2": float(np.mean(x2))}


def within_tier(v: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Crypto arm: unit values minus the mean of their tier's units in the same session and part (ranks within tier)."""
    tier = np.array([int(u.split("|")[1]) for u in v["unit"].to_list()])
    x1, x2 = v["x1"].to_numpy().copy(), v["x2"].to_numpy().copy()
    for k in np.unique(tier):
        m = tier == k
        x1[m] -= x1[m].mean()
        x2[m] -= x2[m].mean()
    return x1, x2


# ============================================================================ the arm rule
def arm(d: pl.DataFrame, s1: str, s2: str, min_n: int, sess_col: str = "sess", crypto: bool = False, seed: int = C.SEED) -> dict:
    res = {"s1": s1, "s2": s2, "min_n": min_n, "parts": {}}
    for k, p in enumerate(("A", "B")):
        v = unit_values(d, p, s1, s2, min_n, sess_col)
        tp = C.trait_part(v["x1"].to_numpy(), v["x2"].to_numpy(), seed=seed + 10 * k)
        e = {"rule": tp, "units": v.height, "decisions_s1": int(v["n1"].sum()), "decisions_s2": int(v["n2"].sum()),
             "level_ratio_s2_over_s1": level_ratio(v), "day_boot": day_boot_rho(d, p, s1, s2, v["unit"].to_list(), sess_col),
             "medians": C.trait_part(*(lambda w: (w["x1"].to_numpy(), w["x2"].to_numpy()))(unit_values(d, p, s1, s2, min_n, sess_col, "median")), seed=seed + 10 * k + 1)}
        if crypto:
            w1, w2 = within_tier(v)
            e["within_tier"] = C.trait_part(w1, w2, seed=seed + 10 * k + 2)
            e["units_by_tier"] = {str(t): int(sum(u.endswith(f"|{t}") for u in v["unit"].to_list())) for t in (0, 1, 2)}
            sym = (d.with_columns(pl.col("symbol").alias("unit")))
            vs = unit_values(sym, p, s1, s2, min_n, sess_col)
            e["symbol_units"] = C.trait_part(vs["x1"].to_numpy(), vs["x2"].to_numpy(), seed=seed + 10 * k + 3)
        e["top_gap"] = (v.with_columns((pl.col("x2") - pl.col("x1")).alias("gap")).sort("gap", descending=True).head(6)
                        .select("unit", "x1", "x2", "n1", "n2").to_dicts())
        res["parts"][p] = e
    pa, pb = res["parts"]["A"]["rule"], res["parts"]["B"]["rule"]
    res["p_dec"] = max(pa["p_le03"], pb["p_le03"]) if pa["p_le03"] is not None and pb["p_le03"] is not None else None
    fa, fb = pa["fisher"].get("p_lt"), pb["fisher"].get("p_lt")
    # analytic companion of the decisive p: Fisher one-sided p of rho <= 0.3 (H1 rho > 0.3) per part, the larger
    ga, gb = pa["fisher"].get("p_gt"), pb["fisher"].get("p_gt")
    res["p_dec_analytic"] = max(ga, gb) if ga is not None and gb is not None else None
    res["fisher_p_lt_max"] = max(fa, fb) if fa is not None and fb is not None else None
    res["rho_ok_both"] = bool(pa["rho"] is not None and pb["rho"] is not None and pa["rho"] >= C.RHO_MAT and pb["rho"] >= C.RHO_MAT)
    res["contra"] = bool(pa["contra"] or pb["contra"])
    return res


def verdicts(res: dict) -> dict:
    """Holm over the two arms' decisive p at the 10th-percentile level (0.10); an arm passes iff rho >= 0.5 in both parts and
    its Holm-adjusted decisive p < 0.10; contradicts iff a part's bootstrap 95th percentile < 0.3. COST-SESS supports iff both
    arms pass; contradicts iff either arm contradicts; else inconclusive."""
    dec = {k: res[k]["p_dec"] for k in ("crypto", "tradfi")}
    adj = C.holm(dec)
    deca = {k: res[k]["p_dec_analytic"] for k in ("crypto", "tradfi")}
    adja = C.holm(deca)
    av = {}
    for k in ("crypto", "tradfi"):
        if res[k]["rho_ok_both"] and adj[k] is not None and adj[k] < C.TRAIT_LEVEL:
            av[k] = "supports"
        elif res[k]["contra"]:
            av[k] = "contradicts"
        else:
            av[k] = "inconclusive"
    if all(v == "supports" for v in av.values()):
        v = "supports"
    elif any(v == "contradicts" for v in av.values()):
        v = "contradicts"
    else:
        v = "inconclusive"
    seg = {p: ("supports" if all(res[k]["parts"][p]["rule"]["pass"] for k in ("crypto", "tradfi")) else
               "contradicts" if any(res[k]["parts"][p]["rule"]["contra"] for k in ("crypto", "tradfi")) else "inconclusive")
           for p in ("A", "B")}
    ps = [x for x in adj.values() if x is not None]
    psa = [x for x in adja.values() if x is not None]
    return {"arm_decisive": dec, "arm_holm": adj, "arm_decisive_analytic": deca, "arm_holm_analytic": adja, "arm_verdicts": av,
            "verdict": v, "part_verdicts": seg, "p_decisive": max(ps) if len(ps) == 2 else None,
            "p_decisive_analytic": max(psa) if len(psa) == 2 else None}


def stop_leg_arm(min_n: int = 50) -> dict:
    """TradFi stop legs (descriptive; COSTAUD's 3 s stop method, an upper bound): per symbol the p90 and mean of stop slip by
    trigger session (cash vs off), the median over symbols of ln(cash p90 / off p90)."""
    key = taker_all().select("symbol", "i", "cls")
    parts = []
    for f in sorted((CA.MEAS / "full" / "stop").glob("*.parquet")):
        s = pl.read_parquet(f, columns=["symbol", "i", "j", "slip"]).filter(pl.col("j") >= 0)
        s = s.join(key, on=["symbol", "i"], how="left").filter(pl.col("cls") == "tradfi")
        if s.height:
            parts.append(s)
    if not parts:
        return {}
    S = pl.concat(parts).filter(pl.col("slip").is_not_nan())
    tt = CA.ms(CA.DAY0) + S["j"].to_numpy().astype(np.int64) * CA.S3
    S = S.with_columns(pl.Series("sess", C.cash_off(C.tf_session(tt)).astype(str)), pl.Series("part", C.part_of(tt)))
    out = {}
    for p in ("A", "B", "all"):
        g = S if p == "all" else S.filter(pl.col("part") == p)
        a = g.group_by("symbol", "sess").agg(pl.len().alias("n"), pl.col("slip").quantile(0.9).alias("p90"), pl.col("slip").mean().alias("mean"))
        c = a.filter(pl.col("sess") == "cash").join(a.filter(pl.col("sess") == "off"), on="symbol", suffix="_off")
        c = c.filter((pl.col("n") >= min_n) & (pl.col("n_off") >= min_n) & (pl.col("p90") > 0) & (pl.col("p90_off") > 0))
        lr = np.log(c["p90"].to_numpy() / c["p90_off"].to_numpy())
        out[p] = {"symbols": c.height, "median_ratio_p90_cash_over_off": float(np.exp(np.median(lr))) if len(lr) else None,
                  "share_cash_gt_off": float((lr > 0).mean()) if len(lr) else None,
                  "pooled": {s: {"n": int(x.height), "p90": float(x["slip"].quantile(0.9)), "p99": float(x["slip"].quantile(0.99))}
                             for s in ("cash", "off") for x in [g.filter(pl.col("sess") == s)] if x.height}}
    return out


def four_way(d: pl.DataFrame, min_n: int) -> dict:
    """TradFi descriptive: Spearman of per-symbol means between every pair of the four sessions, per part."""
    sess = ("us_cash", "extended", "closed_weekday", "weekend")
    out = {}
    for p in ("A", "B"):
        e = {}
        for i in range(4):
            for j in range(i + 1, 4):
                v = unit_values(d, p, sess[i], sess[j], min_n, "session")
                e[f"{sess[i]}|{sess[j]}"] = {"units": v.height, "rho": C.rank_rho(v["x1"].to_numpy(), v["x2"].to_numpy())}
        out[p] = e
    return out


def run() -> dict:
    pr = C.gate()
    T = taker_all()
    cr, tf = crypto_table(T), tf_table(T)
    min_tf = int(pr.get("cost_sess_min_tf", MIN_TF))
    res = {"crypto": arm(cr, "asia", "us", MIN_CRYPTO, crypto=True, seed=C.SEED),
           "tradfi": arm(tf, "cash", "off", min_tf, seed=C.SEED + 100)}
    res["verdict"] = verdicts(res)
    res["arms"] = {"tradfi_closed_only": arm(tf, "cash", "off", min_tf, sess_col="sess_closed", seed=C.SEED + 200),
                   "tradfi_min100": arm(tf, "cash", "off", MIN_CRYPTO, seed=C.SEED + 300),
                   "tradfi_four_way": four_way(tf, min_tf), "tradfi_stop_legs": stop_leg_arm()}
    res["min_tf"] = min_tf
    C.save("cost_sess.json", res)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        r = run()
        print(json.dumps(C.jsonable(r["verdict"]), indent=1))
        for k in ("crypto", "tradfi"):
            print(k, {p: (r[k]["parts"][p]["rule"]["rho"], r[k]["parts"][p]["rule"]["p10"], r[k]["parts"][p]["units"]) for p in ("A", "B")})
