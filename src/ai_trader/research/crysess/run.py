"""CRYSESS tests (block CRYSESS in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/crysess/premise.json exists with every check passed and the frozen pins (functions, constants, derived tables,
the by1h manifest) still match.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \\
        --name crysess -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.crysess.run [usopen ushrvar verdicts]

Segments: llm_in_sample = SIGAUD's halves before 2026-07-01, clean_holdout = SIGAUD's halves after (common.HALVES).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.crysess import common as C
from ai_trader.research.crysess import data as D

ARM_REPS, ARM_PERM = 2000, 2000
# TRT-USOPEN-CRY's controls: the ideation's [b, ln turnover, mean ln s24, ln age] plus the coin-half's mean |z| over its other
# valid bars ('other'). Premise (PS-1 d, disclosed): on placebo columns a coin's all-hour mean |z| persists beyond b (partial
# 0.48 / 0.48), so without 'other' the open-hour statistic would measure the coin's general z-scale, not the open hour.
OPEN_COLS = ("b", "lqv", "lsig", "lage", "other")


def gate() -> dict:
    pr = C.gate()
    from ai_trader.research.crysess.premise import frozen_pins

    now = frozen_pins()
    bad = sorted(k for k, v in pr["pins"].items() if now.get(k) != v)
    if bad:
        raise SystemExit(f"CRYSESS: frozen pins changed since the premise (RB-1): {bad}")
    return pr


def _test(j: pl.DataFrame, col: str, X1: np.ndarray, X2: np.ndarray, seed: int, reps: int = C.N_BOOT, n_perm: int = C.N_PERM) -> dict:
    if j.height < 10:
        return {"n": j.height, "rho": None, "pass": False, "fail": False, "decisive_p": None, "decisive_p_analytic": None}
    t = C.trait_test(j[col].to_numpy(), X1, j[f"{col}_2"].to_numpy(), X2, reps=reps, n_perm=n_perm, seed=seed)
    return t | {"own_label": "supports" if t["pass"] else ("contradicts" if t["fail"] else "inconclusive")}


def _arm(j: pl.DataFrame, col: str, cols: tuple[str, ...], seed: int) -> dict:
    return _test(j, col, D.X_open(j, "", cols), D.X_open(j, "_2", cols), seed, ARM_REPS, ARM_PERM) if j.height >= 10 else {"n": j.height, "rho": None}


def breakeven_open(j: pl.DataFrame) -> dict:
    """Registered read: the open-hour excess e = g - other (open mean |z| minus the coin-half's other-hour mean |z|); coins
    sorted by half-1 e; the half-2 mean e of the top / bottom quintile minus the half-2 pooled mean e; matters iff the top
    quintile's excess is >= 0.5 (the ideation's bar, in |z| units). Reported beside it: the same on raw g."""
    if j.height < 10:
        return {"n": j.height}
    out = {"n": int(j.height), "q": max(1, j.height // 5), "pooled_h2_other_hours": float(j["other_2"].mean())}
    for name, x, y in (("excess", (j["g"] - j["other"]).to_numpy(), (j["g_2"] - j["other_2"]).to_numpy()), ("raw_g", j["g"].to_numpy(), j["g_2"].to_numpy())):
        o = np.argsort(x)
        q = out["q"]
        out[name] = {"pooled_h2": float(y.mean()), "top_h2": float(y[o[-q:]].mean()), "bottom_h2": float(y[o[:q]].mean()),
                     "top_minus_pooled": float(y[o[-q:]].mean() - y.mean()), "bottom_minus_pooled": float(y[o[:q]].mean() - y.mean())}
    out["matters"] = bool(out["excess"]["top_minus_pooled"] >= C.BREAKEVEN_OPEN)
    return out


def breakeven_share(j: pl.DataFrame) -> dict:
    """Coins sorted by half-1 u: the half-2 cash-hour variance scale of the top / bottom quintile relative to all coins,
    sqrt(mean u_2 of the quintile / mean u_2), and the move of a 4-sigma stop held through the cash hours, 4 |scale - 1|;
    matters iff that move is >= 0.25 sigma."""
    if j.height < 10:
        return {"n": j.height}
    x, y = j["u"].to_numpy(), j["u_2"].to_numpy()
    o = np.argsort(x)
    q = max(1, len(x) // 5)
    st, sb = float(np.sqrt(y[o[-q:]].mean() / y.mean())), float(np.sqrt(y[o[:q]].mean() / y.mean()))
    return {"n": int(len(x)), "q": q, "pooled_h2_share": float(y.mean()), "top_h2_share": float(y[o[-q:]].mean()), "bottom_h2_share": float(y[o[:q]].mean()),
            "scale_top": st, "scale_bottom": sb, "stop_move_top_sigma": 4 * abs(st - 1), "stop_move_bottom_sigma": 4 * abs(sb - 1),
            "matters": bool(max(4 * abs(st - 1), 4 * abs(sb - 1)) >= C.BREAKEVEN_STOP)}


def _pooled(j: pl.DataFrame, cols: tuple[str, ...]) -> dict:
    return {f"mean_{c}": [float(j[c].mean()), float(j[f"{c}_2"].mean())] for c in cols} | {f"sd_{c}": [float(j[c].std()), float(j[f"{c}_2"].std())] for c in cols}


# ============================================================================ TRT-USOPEN-CRY
def bn_arm(seg: str, seed: int, by_units: pl.DataFrame | None = None) -> dict:
    """Arm: TRT-USOPEN-CRY's statistic on bn1h (Binance USD-M 1h, filler runs removed; house path rebuilt on Binance bars;
    controls from VOVREP's frozen bn_daily) over SIGAUD's halves; plus cross-venue agreement (Spearman across coins of the
    Binance and the Bybit g of the same coin in the same half)."""
    from ai_trader.research.crysess.premise import _bn_frame
    from ai_trader.research.tftrait.common import spearman

    pr = C.load("premise.json")
    Db, Hb, Fb = D.load(D.DAYS_BN, pr["days_bn_sha256"]), D.load(D.HALVES_BN, pr["halves_bn_sha256"]), _bn_frame()
    j = D.units(Db, Hb, Fb, seg)
    out = {"test": _arm(j, "g", OPEN_COLS, seed), "units": j.height}
    if by_units is not None:
        x = j.select("sym", "g", "g_2").join(by_units.select("sym", pl.col("g").alias("gy"), pl.col("g_2").alias("gy_2")), on="sym")
        out["cross_venue"] = {"coins": x.height, "half1": spearman(x["g"].to_numpy(), x["gy"].to_numpy()) if x.height >= 10 else None,
                              "half2": spearman(x["g_2"].to_numpy(), x["gy_2"].to_numpy()) if x.height >= 10 else None}
    return out


def usopen_segment(Dy: pl.DataFrame, Hv: pl.DataFrame, F: pl.DataFrame, seg: str, seed: int) -> dict:
    j = D.units(Dy, Hv, F, seg)
    cols = OPEN_COLS
    prim = _test(j, "g", D.X_open(j, "", cols), D.X_open(j, "_2", cols), seed)
    jm = j.filter((pl.col("n_mon") >= C.MIN_MONDAYS) & (pl.col("n_mon_2") >= C.MIN_MONDAYS) & pl.col("g_mon").is_finite() & pl.col("g_mon_2").is_finite())
    arms = {"spec_controls_without_other": _arm(j, "g", ("b", "lqv", "lsig", "lage"), seed + 2),
            "monday_opens": _arm(jm, "g_mon", cols, seed + 1),
            "without_b": _arm(j, "g", ("lqv", "lsig", "lage", "other"), seed + 3),
            "young_lt_180d": _arm(j.filter(pl.col("age") < C.YOUNG_D), "g", cols, seed + 4),
            "binance": bn_arm(seg, seed + 5, j)}
    return {"units": j["sym"].to_list(), "n_units": j.height, "halves": [[C.iso(x) for x in h] for h in C.HALVES[seg]],
            "median_opens": [float(j["n_open"].median()), float(j["n_open_2"].median())], "primary": prim, "pooled": _pooled(j, ("g", "other", "b")),
            "breakeven": breakeven_open(j), "arms": arms, "pass": prim["pass"], "fail": prim["fail"], "decisive_p": prim.get("decisive_p"),
            "decisive_p_analytic": prim.get("decisive_p_analytic")}


def _tables(pr: dict) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    return D.load(D.DAYS, pr["days_sha256"]), D.load(D.HALVES_T, pr["halves_sha256"]), D.sigaud_frame()


def usopen() -> dict:
    pr = gate()
    Dy, Hv, F = _tables(pr)
    out = {"segments": {seg: usopen_segment(Dy, Hv, F, seg, C.SEED + 100 * k) for k, seg in enumerate(("IS", "HO"))}}
    out |= _summary(out)
    C.save("res_usopen.json", out)
    return out


# ============================================================================ TRT-USHRVAR-CRY
def ushrvar_segment(Dy: pl.DataFrame, Hv: pl.DataFrame, F: pl.DataFrame, seg: str, seed: int) -> dict:
    j = D.units(Dy, Hv, F, seg, share=True)
    cols = ("lsig", "lqv", "lage", "g")
    prim = _test(j, "u", D.X_share(j), D.X_share(j, "_2"), seed)
    ja = D.units(Dy, Hv, F, seg).filter((pl.col("n_asia") >= C.MIN_ASIA) & (pl.col("n_asia_2") >= C.MIN_ASIA) & pl.col("g_asia").is_finite() & pl.col("g_asia_2").is_finite())
    arms = {"asia_block_share_control": _arm(j.filter(pl.col("u_pb").is_finite() & pl.col("u_pb_2").is_finite()), "u", cols + ("u_pb",), seed + 5),
            "incl_open_bar_u7": _arm(j, "u7", cols, seed + 1),
            "log_ratio_of_sums_L": _arm(j.filter(pl.col("L").is_finite() & pl.col("L_2").is_finite()), "L", cols, seed + 2),
            "without_open_control": _arm(j, "u", ("lsig", "lqv", "lage"), seed + 3),
            "asia_open_bar": _arm(ja, "g_asia", ("b", "lqv", "lsig", "lage"), seed + 4)}
    return {"units": j["sym"].to_list(), "n_units": j.height, "halves": [[C.iso(x) for x in h] for h in C.HALVES[seg]],
            "median_days": [float(j["n_days"].median()), float(j["n_days_2"].median())], "primary": prim, "pooled": _pooled(j, ("u", "u7", "L")),
            "breakeven": breakeven_share(j), "arms": arms, "pass": prim["pass"], "fail": prim["fail"], "decisive_p": prim.get("decisive_p"),
            "decisive_p_analytic": prim.get("decisive_p_analytic")}


def ushrvar() -> dict:
    pr = gate()
    Dy, Hv, F = _tables(pr)
    out = {"segments": {seg: ushrvar_segment(Dy, Hv, F, seg, C.SEED + 1000 + 100 * k) for k, seg in enumerate(("IS", "HO"))}}
    out |= _summary(out)
    C.save("res_ushrvar.json", out)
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
FILES = {"TRT-USOPEN-CRY": "res_usopen.json", "TRT-USHRVAR-CRY": "res_ushrvar.json"}


def verdicts() -> dict:
    """TRT-USOPEN-CRY is the primary (its own rule, raw decisive p). TRT-USHRVAR-CRY: Holm over the two ids' decisive p (the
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
    for step in (sys.argv[1:] or ["usopen", "ushrvar", "verdicts"]):
        globals()[step]()
        C.log(step, "done")
