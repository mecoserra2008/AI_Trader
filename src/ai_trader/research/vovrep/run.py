"""VOVREP tests (block VOVREP in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/vovrep/premise.json exists with every check passed and the frozen pins (functions, constants, derived tables,
bn1h manifests) still match.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \\
        --name vovrep -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.vovrep.run [allperp bn verdicts]

Segments: llm_in_sample = halves before 2026-07-01, clean_holdout = halves after (common.A_HALVES, the premise's bn1h IS split,
common.BN_HO).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.vovrep import common as C
from ai_trader.research.vovrep import data as D

ARM_REPS, ARM_PERM = 2000, 2000


def gate() -> dict:
    pr = C.gate()
    from ai_trader.research.vovrep.premise import frozen_pins

    now = frozen_pins()
    bad = sorted(k for k, v in pr["pins"].items() if now.get(k) != v)
    if bad:
        raise SystemExit(f"VOVREP: frozen pins changed since the premise (RB-1): {bad}")
    return pr


def breakeven(j: pl.DataFrame, b1: str = "b", b2: str = "b_2") -> dict:
    """Cost break-even read: coins sorted by half-1 b; the half-2 sigma scale of the top / bottom quintile relative to all
    coins, exp((mean half-2 b of the quintile - mean half-2 b of all) / 2); the move of a 4-sigma stop in sigma units,
    4 |scale - 1|; the allowance matters iff that move is >= 0.25 sigma."""
    if j.height < 10:
        return {"n": j.height}
    x, y = j[b1].to_numpy(), j[b2].to_numpy()
    o = np.argsort(x)
    q = max(1, len(x) // 5)
    top, bot = y[o[-q:]], y[o[:q]]
    st, sb = float(np.exp((top.mean() - y.mean()) / 2)), float(np.exp((bot.mean() - y.mean()) / 2))
    return {"n": int(len(x)), "q": q, "scale_top": st, "scale_bottom": sb, "stop_move_top_sigma": 4 * abs(st - 1), "stop_move_bottom_sigma": 4 * abs(sb - 1),
            "matters": bool(max(4 * abs(st - 1), 4 * abs(sb - 1)) >= 0.25)}


def _test(j: pl.DataFrame, col: str, X1: np.ndarray, X2: np.ndarray, seed: int, reps: int = C.N_BOOT, n_perm: int = C.N_PERM) -> dict:
    if j.height < 10:
        return {"n": j.height, "rho": None, "pass": False, "fail": False}
    t = C.trait_test(j[col].to_numpy(), X1, j[f"{col}_2"].to_numpy(), X2, reps=reps, n_perm=n_perm, seed=seed)
    return t | {"own_label": "supports" if t["pass"] else ("contradicts" if t["fail"] else "inconclusive")}


def _arm(j: pl.DataFrame, seed: int, turn: str = "turn") -> dict:
    if j.height < 10:
        return {"n": j.height, "rho": None}
    return _test(j, "b", D.controls(j, turn), D.controls(j, turn, "_2"), seed, ARM_REPS, ARM_PERM)


def _disattenuated(rho, units: list[str], parts) -> dict:
    """Arm (reported, never the verdict): split-half reliability of b in each half from odd vs even days (t // 1 day parity):
    Spearman across the units of b_odd and b_even, Spearman-Brown rel = 2 r / (1 + r); disattenuated rho = rho / sqrt(rel1 rel2)
    when both are positive. parts: per half, (b_odd, b_even) tables with columns sym, b."""
    from ai_trader.research.tftrait.common import spearman

    rel = []
    for odd, even in parts:
        jj = odd.filter(pl.col("sym").is_in(units)).select("sym", "b").join(even.select("sym", pl.col("b").alias("b_e")), on="sym")
        r = spearman(jj["b"].to_numpy(), jj["b_e"].to_numpy()) if jj.height >= 10 else None
        rel.append(None if r is None or not np.isfinite(r) else 2 * r / (1 + r))
    ok = rho is not None and all(x is not None and x > 0 for x in rel)
    return {"split_half_rel": rel, "disattenuated_rho": float(rho / np.sqrt(rel[0] * rel[1])) if ok else None}


def _pooled(j: pl.DataFrame) -> dict:
    return {k: float(j[c].mean()) for k, c in (("mean_b_h1", "b"), ("mean_b_h2", "b_2"), ("mean_b_level_h1", "b_level"), ("mean_b_level_h2", "b_level_2"))} | {
        "sd_b_h1": float(j["b"].std()), "sd_b_h2": float(j["b_2"].std())}


# ============================================================================ REP-VOV-ALLPERP
def allperp_segment(H: pl.DataFrame, Hp: pl.DataFrame, seg: str, sig_units: set[str], seed: int) -> dict:
    j = D.allperp_units(H, seg)
    X1, X2 = D.controls(j), D.controls(j, sfx="_2")
    prim = _test(j, "b", X1, X2, seed)
    lev = _test(j, "b_level", X1, X2, seed + 1)
    arms = {"closed": _arm(j.filter(pl.col("closed")), seed + 2), "surviving": _arm(j.filter(~pl.col("closed")), seed + 3),
            "young_lt_180d": _arm(j.filter(pl.col("age_min") < C.YOUNG_D), seed + 4),
            "not_in_trt_sigbias_units": _arm(j.filter(~pl.col("sym").is_in(sorted(sig_units))), seed + 5),
            "in_trt_sigbias_units": _arm(j.filter(pl.col("sym").is_in(sorted(sig_units))), seed + 6),
            "with_pegged": _arm(D.allperp_units(Hp, seg), seed + 7)}
    par = [tuple(D.half_table_daily(H.filter(((pl.col("t") // C.DAY) % 2) == k), *h) for k in (1, 0)) for h in C.A_HALVES[seg]]
    arms["disattenuated"] = _disattenuated(prim.get("rho"), j["sym"].to_list(), par)
    return {"units": j["sym"].to_list(), "n_units": j.height, "halves": [[C.iso(x) for x in h] for h in C.A_HALVES[seg]],
            "floors": [C.a_floor(*C.A_HALVES[seg][0]), C.a_floor(*C.A_HALVES[seg][1])], "median_days": [float(j["n"].median()), float(j["n_2"].median())],
            "primary": prim, "level_arm": lev, "pooled": _pooled(j), "breakeven": breakeven(j), "arms": arms,
            "pass": prim["pass"], "fail": prim["fail"], "decisive_p": prim.get("decisive_p"), "decisive_p_analytic": prim.get("decisive_p_analytic")}


def allperp() -> dict:
    pr = gate()
    from ai_trader.research.vovrep.premise import sigaud_units

    H = D.load_allperp_house(pr["allperp_house_sha256"])
    Hp = D.load_allperp_house(pr["allperp_house_sha256"], pegged=True)
    U = sigaud_units()
    out = {"segments": {seg: allperp_segment(H, Hp, seg, set(U[seg]["sym"].to_list()), C.SEED + 100 * k) for k, seg in enumerate(("IS", "HO"))}}
    out |= _summary(out)
    C.save("res_allperp.json", out)
    return out


# ============================================================================ REP-VOV-BN
def _cross_venue(B: pl.DataFrame, seg: str) -> dict:
    """Arm: Spearman across coins of the Binance b and the Bybit b (SIGAUD's daily table) of the same coin over the same half
    (SIGAUD's halves), for coins eligible on both venues in that half."""
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.sigaud.run import half_table
    from ai_trader.research.vovrep.premise import _sigaud_daily

    from ai_trader.research.tftrait.common import spearman

    Fb = B.filter(pl.col("full") & pl.col("age_d").is_not_null())
    Fy = _sigaud_daily().filter(pl.col("full") & pl.col("age_d").is_not_null())
    out = {}
    for k, h in enumerate(SC.HALVES[seg], start=1):
        a = half_table(Fb, *h).filter((pl.col("n") >= C.MIN_ORIGINS_HALF) & (pl.col("qv") > 0))
        b = half_table(Fy, *h).filter((pl.col("n") >= C.MIN_ORIGINS_HALF) & (pl.col("qv") > 0))
        jj = a.select("sym", "b").join(b.select("sym", pl.col("b").alias("b_by")), on="sym")
        out[f"half{k}"] = {"coins": jj.height, "spearman_bn_vs_by": spearman(jj["b"].to_numpy(), jj["b_by"].to_numpy()) if jj.height >= 10 else None,
                           "halves": [C.iso(x) for x in h]}
    return out


def bn_segment(B: pl.DataFrame, seg: str, h1, h2, seed: int) -> dict:
    j = D.bn_units(B, h1, h2)
    X1, X2 = D.controls(j, "qv"), D.controls(j, "qv", "_2")
    prim = _test(j, "b", X1, X2, seed)
    lev = _test(j, "b_level", X1, X2, seed + 1)
    from ai_trader.research.sigaud import common as SC

    Bf = B.with_columns(((pl.col("t") - pl.col("first_bn_ms")) / C.DAY).alias("age_first"))
    arms = {"sigaud_halves": _arm(D.bn_units(B, *SC.HALVES[seg]), seed + 2, "qv"),
            "first_bar_age": _arm(D.bn_units(Bf, h1, h2, "age_first"), seed + 3, "qv"),
            "cross_venue": _cross_venue(B, seg)}
    from ai_trader.research.sigaud.run import half_table

    F = B.filter(pl.col("full") & pl.col("age_d").is_not_null())
    par = [tuple(half_table(F.filter(((pl.col("t") // C.DAY) % 2) == k), *h) for k in (1, 0)) for h in (h1, h2)]
    arms["disattenuated"] = _disattenuated(prim.get("rho"), j["sym"].to_list(), par)
    return {"units": j["sym"].to_list(), "n_units": j.height, "halves": [[C.iso(x) for x in h] for h in (h1, h2)],
            "median_origins": [float(j["n"].median()), float(j["n_2"].median())], "primary": prim, "level_arm": lev, "pooled": _pooled(j),
            "breakeven": breakeven(j), "arms": arms, "pass": prim["pass"], "fail": prim["fail"], "decisive_p": prim.get("decisive_p"),
            "decisive_p_analytic": prim.get("decisive_p_analytic")}


def bn() -> dict:
    pr = gate()
    B = D.load_bn_daily(pr["bn_daily_sha256"])
    h1, h2 = (tuple(int(x) for x in h) for h in pr["bn_is_halves"])
    out = {"segments": {"IS": bn_segment(B, "IS", h1, h2, C.SEED + 1000), "HO": bn_segment(B, "HO", *C.BN_HO, C.SEED + 1100)}}
    # arms on other IS halves: D-BN1H-QA's pilot halves (the desk's recommendation) and the long-history split with the most
    # coins (reported only when they differ from the registered halves)
    for k, (name, key) in enumerate((("desk_pilot_halves", "bn_pilot_halves"), ("long_history_2021", "bn_long_history"))):
        a1, a2 = (tuple(int(x) for x in h) for h in pr[key])
        if (a1, a2) != (h1, h2):
            out["segments"]["IS"]["arms"][name] = _arm(D.bn_units(B, a1, a2), C.SEED + 1200 + k, "qv") | {
                "halves": [[C.iso(x) for x in h] for h in (a1, a2)]}
    out |= _summary(out)
    C.save("res_bn.json", out)
    return out


def _summary(out: dict) -> dict:
    s = out["segments"]
    va, vb, ov = C.two_part(s["IS"]["pass"], s["IS"]["fail"], s["HO"]["pass"], s["HO"]["fail"])
    ps = [s[k]["decisive_p"] for k in ("IS", "HO")]
    pa = [s[k]["decisive_p_analytic"] for k in ("IS", "HO")]
    return {"verdicts": {"IS": va, "HO": vb, "overall": ov},
            "decisive_p": max(ps) if all(p is not None for p in ps) else None,
            "decisive_p_analytic": max(pa) if all(p is not None for p in pa) else None}


# ============================================================================ block rule
FILES = {"REP-VOV-ALLPERP": "res_allperp.json", "REP-VOV-BN": "res_bn.json"}


def verdicts() -> dict:
    """REP-VOV-ALLPERP is the primary (its own rule, raw decisive p). REP-VOV-BN: Holm over the two ids' decisive p (the
    larger segment p); it supports in a segment only if its own rule passes there and its Holm-adjusted p < 0.10 (a segment
    its own rule calls 'supports' is written 'inconclusive' otherwise); it contradicts iff its own fail condition holds.
    Reported: Holm on the analytic companions; Sidak at ledger n_trials of the id's ledger family (TRAIT -> FORECAST) and of
    PROGRAM (origin's ledger files) on the decisive and the analytic p."""
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = {h: C.load(f) for h, f in FILES.items()}
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hb = C.holm({h: R[h]["decisive_p"] for h in R})
    ha = C.holm({h: R[h]["decisive_p_analytic"] for h in R})
    out = {}
    for h, r in R.items():
        v = dict(r["verdicts"])
        if h != C.PRIMARY and not (hb[h] is not None and hb[h] < C.LEVEL):
            v = {k: ("inconclusive" if x == "supports" else x) for k, x in v.items()}
        out[h] = {"verdicts": v, "own_rule": r["verdicts"], "decisive_p": r["decisive_p"], "decisive_p_analytic": r["decisive_p_analytic"],
                  "holm": hb.get(h), "holm_analytic": ha.get(h), "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r["decisive_p"], nt[fam[h]]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]),
                            "family_analytic": C.sidak(r["decisive_p_analytic"], nt[fam[h]]), "program_analytic": C.sidak(r["decisive_p_analytic"], nt["PROGRAM"])}}
    res = {"ids": out, "n_trials": nt}
    C.save("verdicts.json", res)
    return res


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["allperp", "bn", "verdicts"]):
        r = globals()[step]()
        C.log(step, "done")
