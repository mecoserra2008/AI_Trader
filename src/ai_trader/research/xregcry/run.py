"""XREGCRY tests (block XREGCRY in research/hypotheses.yaml; code frozen at the premise commit). RB-1: refuses to start unless
data/research/xregcry/premise.json has all_pass and the frozen pins (functions, constants, derived tables, input manifests)
still match.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \\
        --name xregcry -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.xregcry.run [ushrvar corr2160 verdicts]

Segments: REP-USHRVAR-XR row R1 (llm_in_sample: 2021-01 .. 2022-12 -> 2024-07 .. 2026-06) and row R2 (clean_holdout: 2025-07 ..
2026-06 -> 2026-07 .. 2026-12-27); OSA-CORR-2160 IS origins 2021-07-05 .. 2026-05-25 (llm_in_sample) and HO 2026-07-06 .. 11-16
(clean_holdout). D-COSTOP-ERA (listed under XREGCRY in the ideation) was registered and run by KILLFUT (7aadd27); not here.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.xregcry import common as C
from ai_trader.research.xregcry import data as D

ARM_REPS, ARM_PERM = 2000, 2000


def gate() -> dict:
    pr = C.gate()
    from ai_trader.research.xregcry.premise import frozen_pins

    now = frozen_pins()
    bad = sorted(k for k, v in pr["pins"].items() if now.get(k) != v)
    if bad:
        raise SystemExit(f"XREGCRY: frozen pins changed since the premise (RB-1): {bad}")
    return pr


def _label(t: dict) -> str:
    return "supports" if t.get("pass") else ("contradicts" if t.get("fail") else "inconclusive")


def _test(j: pl.DataFrame, col: str, cols: tuple[str, ...], seed: int, reps: int = C.N_BOOT, n_perm: int = C.N_PERM) -> dict:
    if j.height < 10:
        return {"n": j.height, "rho": None, "pass": False, "fail": False, "decisive_p": None, "decisive_p_analytic": None, "own_label": "inconclusive"}
    t = C.share_test(j[col].to_numpy(), D.X(j, "", cols), j[f"{col}_2"].to_numpy(), D.X(j, "_2", cols), reps=reps, n_perm=n_perm, seed=seed)
    lo, hi = C.fisher_ci(t["rho"], t["n"], len(cols))
    return t | {"own_label": _label(t), "fisher_ci90": [lo, hi]}


def _arm(j: pl.DataFrame, col: str, cols: tuple[str, ...], seed: int) -> dict:
    t = _test(j, col, cols, seed, ARM_REPS, ARM_PERM)
    return {k: t.get(k) for k in ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher_lb", "fisher_contra", "fisher_ci90", "pass", "fail", "own_label",
                                  "decisive_p", "decisive_p_analytic")}


def breakeven_share(j: pl.DataFrame) -> dict:
    """crysess.run.breakeven_share's read: coins sorted by block-1 u; the block-2 cash-hour variance scale of the top / bottom
    quintile relative to all coins, sqrt(mean u_2 of the quintile / mean u_2), and the move of a 4-sigma stop held through the
    cash hours, 4 |scale - 1|; matters iff that move is >= 0.25 sigma."""
    if j.height < 10:
        return {"n": j.height}
    x, y = j["u"].to_numpy(), j["u_2"].to_numpy()
    o = np.argsort(x)
    q = max(1, len(x) // 5)
    st, sb = float(np.sqrt(y[o[-q:]].mean() / y.mean())), float(np.sqrt(y[o[:q]].mean() / y.mean()))
    return {"n": int(len(x)), "q": q, "pooled_h2_share": float(y.mean()), "top_h2_share": float(y[o[-q:]].mean()), "bottom_h2_share": float(y[o[:q]].mean()),
            "scale_top": st, "scale_bottom": sb, "stop_move_top_sigma": 4 * abs(st - 1), "stop_move_bottom_sigma": 4 * abs(sb - 1),
            "matters": bool(max(4 * abs(st - 1), 4 * abs(sb - 1)) >= C.BREAKEVEN_STOP)}


# ============================================================================ REP-USHRVAR-XR
def share_row(Dy: pl.DataFrame, Hv: pl.DataFrame, F: pl.DataFrame, row: str, seed: int, pr: dict | None = None) -> dict:
    """One row: the primary (u on SHARE_COLS) and the registered arms."""
    j = D.units(Dy, Hv, F, row)
    if pr is not None and j["sym"].to_list() != pr["units_coins"][row]:
        raise SystemExit(f"XREGCRY {row}: units differ from the premise (RB-1)")
    prim = _test(j, "u", C.SHARE_COLS, seed)
    jp = j.filter(pl.col("u_pb").is_finite() & pl.col("u_pb_2").is_finite())
    ja = j.filter((pl.col("n_asia") >= C.MIN_ASIA) & (pl.col("n_asia_2") >= C.MIN_ASIA) & pl.col("g_asia").is_finite() & pl.col("g_asia_2").is_finite())
    jl = j.filter(pl.col("L").is_finite() & pl.col("L_2").is_finite())
    jf = D.units(Dy, Hv, F, row, universe=D.bn_symbols())
    arms = {"parent_controls (lsig, lqv, lage, g)": _arm(j, "u", C.PARENT_COLS, seed + 1),
            "asia_block_share_control (+ u 00-05 ET)": _arm(jp, "u", C.SHARE_COLS + ("u_pb",), seed + 2),
            "asia_block_share_as_trait (u 00-05 ET)": _arm(jp, "u_pb", C.SHARE_COLS, seed + 3),
            "asia_open_bar_abs_z (01:00 UTC weekdays)": _arm(ja, "g_asia", ("b", "lqv", "lsig", "lage"), seed + 4),
            "incl_open_bar_u7 (09-16 ET)": _arm(j, "u7", C.SHARE_COLS, seed + 5),
            "log_ratio_of_sums_L": _arm(jl, "L", C.SHARE_COLS, seed + 6),
            "with_filler_coins": _arm(jf, "u", C.SHARE_COLS, seed + 7)}
    pooled = {f"mean_{c}": [float(j[c].mean()), float(j[f"{c}_2"].mean())] for c in ("u", "u7", "u_pb", "g", "other")} | \
             {f"sd_{c}": [float(j[c].std()), float(j[f"{c}_2"].std())] for c in ("u", "u7", "u_pb")}
    return {"units": j["sym"].to_list(), "n_units": j.height, "blocks": [[C.iso(x) for x in h] for h in C.ROWS[row]],
            "median_days": [float(j["n_days"].median()), float(j["n_days_2"].median())] if j.height else None, "primary": prim, "arms": arms,
            "pooled": pooled, "breakeven": breakeven_share(j), "pass": prim["pass"], "fail": prim["fail"], "decisive_p": prim.get("decisive_p"),
            "decisive_p_analytic": prim.get("decisive_p_analytic")}


def ushrvar() -> dict:
    pr = gate()
    Dy, Hv, F = D.load(D.DAYS_BN, pr["days_bn_sha256"]), D.load(D.HALVES_BN, pr["halves_bn_sha256"]), D.bn_frame()
    out = {"rows": {row: share_row(Dy, Hv, F, row, C.SEED + 100 + 1000 * k, pr) for k, row in enumerate(("R1", "R2"))}}
    # arm: the lake's Bybit coins (the same rule and code on Bybit LAST 1h bars; the lake's own daily controls)
    Dl, Hl, Fl = D.load(D.DAYS_LK, pr["days_lk_sha256"]), D.load(D.HALVES_LK, pr["halves_lk_sha256"]), D.lake_frame(pr["daily_lk_sha256"])
    out["lake_arm"] = {}
    for k, row in enumerate(("R1", "R2")):
        j = D.units(Dl, Hl, Fl, row, universe=pr["lake_symbols"])
        out["lake_arm"][row] = _arm(j, "u", C.SHARE_COLS, C.SEED + 5000 + 100 * k) | {"units": j["sym"].to_list()}
    a, b = out["rows"]["R1"], out["rows"]["R2"]
    va, vb, ov = C.two_part(a["pass"], a["fail"], b["pass"], b["fail"])
    out["verdicts"] = {"R1": va, "R2": vb, "overall": ov}
    ps, pa = [a["decisive_p"], b["decisive_p"]], [a["decisive_p_analytic"], b["decisive_p_analytic"]]
    out["decisive_p"] = max(ps) if all(p is not None for p in ps) else None
    out["decisive_p_analytic"] = max(pa) if all(p is not None for p in pa) else None
    C.save("res_ushrvar.json", out)
    return out


# ============================================================================ OSA-CORR-2160
def osa_segment(rows: pl.DataFrame, seed: int, eras: dict | None = None) -> dict:
    """Mean per-origin Spearman gain of L2160 over L against the next-720 h stress-hour correlation Y (coins with L, L2160 and
    Y finite; >= 20 per origin); stresscorr.common.mean_test; pass iff mean > 0 and decisive p < 0.05; fail iff the larger
    one-sided 95 % upper bound < 0."""
    e = rows.filter(pl.col("L").is_not_nan() & pl.col("L2160").is_not_nan() & pl.col("Y").is_not_nan())
    o, a, b = D.per_origin(e, "L2160")
    t = C.mean_test(a - b, seed=seed)
    keep = e.filter(pl.col("origin").is_in(o.tolist()))
    L, L2 = keep["L"].to_numpy(), keep["L2160"].to_numpy()
    out = {"test": t, "origins": int(len(o)), "coin_origins": keep.height, "symbols": int(keep["sym"].n_unique()),
           "mean_spearman_L2160": float(a.mean()) if len(a) else None, "mean_spearman_L": float(b.mean()) if len(b) else None,
           "per_origin": {"origin": [C.iso(x) for x in o], "d": (a - b).tolist()},
           "breakeven_switch_share": float(np.mean((L2 > C.CORR_THR) != (L > C.CORR_THR))) if keep.height else None,
           "pass": bool(t["pass_mean"]), "fail": bool(t["contra"])}
    out["breakeven_matters"] = bool(out["breakeven_switch_share"] is not None and out["breakeven_switch_share"] >= C.BREAKEVEN_SWITCH)
    arms = {}
    _o, a1, b1 = D.per_origin(e, "L1440")
    arms["L1440_vs_L"] = {"test": C.mean_test(a1 - b1, seed=seed + 1), "origins": int(len(_o))}
    _o, a2, b2 = D.per_origin(e, "L2160", "L1440")
    arms["L2160_vs_L1440"] = {"test": C.mean_test(a2 - b2, seed=seed + 2), "origins": int(len(_o))}
    nb = e.filter(pl.col("L") <= C.CORR_THR)
    _o, a3, b3 = D.per_origin(nb, "L2160")
    arms["non_btc_beta_only (L <= 0.7)"] = {"test": C.mean_test(a3 - b3, seed=seed + 3), "origins": int(len(_o))}
    nf = e.filter(~pl.col("sym").is_in(sorted(C.FILLER_COINS)))
    _o, a4, b4 = D.per_origin(nf, "L2160")
    arms["without_filler_coins"] = {"test": C.mean_test(a4 - b4, seed=seed + 4), "origins": int(len(_o))}
    ep = rows.filter(pl.col("L").is_not_nan() & pl.col("L2160").is_not_nan() & pl.col("Yp").is_not_nan())
    _o, a5, b5 = D.per_origin(ep, "L2160", "L", "Yp")
    arms["all_hour_outcome_Yp"] = {"test": C.mean_test(a5 - b5, seed=seed + 5), "origins": int(len(_o))}
    if eras:
        for k, (lo, hi) in eras.items():
            m = (o >= lo) & (o < hi)
            arms[f"era {k}"] = {"test": C.mean_test((a - b)[m], seed=seed + 6), "origins": int(m.sum())}
    out["arms"] = {k: v | {"own_label": "supports" if v["test"].get("pass_mean") else ("contradicts" if v["test"].get("contra") else "inconclusive")}
                   for k, v in arms.items()}
    return out


def corr2160() -> dict:
    pr = gate()
    P = D.bn_panel()
    st = D.stress(P)
    res = {"segments": {}}
    for k, (seg, (lo, hi)) in enumerate(C.OSA_SEG.items()):
        rows = D.osa_rows(P, st, lo, hi, with_target=True)
        rows.write_parquet(C.guard(C.OUT / f"osa_rows_{seg}.parquet"), compression="zstd")
        r = osa_segment(rows, C.SEED + 200 + 100 * k, C.ERAS_OSA if seg == "IS" else None)
        if r["origins"] > pr["osa_origins"][seg]:
            raise SystemExit(f"OSA-CORR-2160 {seg}: more origins than the premise counted (RB-1)")
        res["segments"][seg] = r
    a, b = res["segments"]["IS"], res["segments"]["HO"]
    va, vb, ov = C.two_part(a["pass"], a["fail"], b["pass"], b["fail"])
    res["verdicts"] = {"IS": va, "HO": vb, "overall": ov}
    res["decisive_p"] = max(x["test"]["decisive_p"] if x["test"]["decisive_p"] is not None else 1.0 for x in (a, b))
    res["decisive_p_analytic"] = max(x["test"]["p_hac"] if x["test"]["p_hac"] is not None else 1.0 for x in (a, b))
    C.save("res_corr2160.json", res)
    return res


# ============================================================================ block rule
FILES = {"REP-USHRVAR-XR": "res_ushrvar.json", "OSA-CORR-2160": "res_corr2160.json"}
SEGKEYS = {"REP-USHRVAR-XR": ("R1", "R2"), "OSA-CORR-2160": ("IS", "HO")}


def verdicts() -> dict:
    """REP-USHRVAR-XR is the programme primary (its own rule at its raw decisive p; level 0.10 as TRT-USHRVAR-CRY).
    OSA-CORR-2160 is the only secondary: the Holm p over the secondaries equals its raw decisive p; it supports in a segment only
    if its own rule passes there and that p < 0.05. Reported, not the verdict: Holm over both ids on the decisive and on the
    analytic p; Sidak at ledger n_trials of each id's ledger family and of PROGRAM (origin's ledger files) on both p."""
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = {h: C.load(f) for h, f in FILES.items()}
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hs = C.holm({h: R[h]["decisive_p"] for h in C.SECONDARIES})
    hb = C.holm({h: R[h]["decisive_p"] for h in R})
    ha = C.holm({h: R[h]["decisive_p_analytic"] for h in R})
    out = {}
    for h, r in R.items():
        a, b = SEGKEYS[h]
        v = {"llm_in_sample": r["verdicts"][a], "clean_holdout": r["verdicts"][b], "overall": r["verdicts"]["overall"]}
        if h in C.SECONDARIES and not (hs[h] is not None and hs[h] < C.OSA_LEVEL):
            v = {k: ("inconclusive" if x == "supports" else x) for k, x in v.items()}
        out[h] = {"verdicts": v, "own_rule": r["verdicts"], "decisive_p": r["decisive_p"], "decisive_p_analytic": r["decisive_p_analytic"],
                  "block_holm_secondaries": hs.get(h), "holm_all": hb.get(h), "holm_all_analytic": ha.get(h), "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r["decisive_p"], nt[fam[h]]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]),
                            "family_analytic": C.sidak(r["decisive_p_analytic"], nt[fam[h]]), "program_analytic": C.sidak(r["decisive_p_analytic"], nt["PROGRAM"])}}
    res = {"ids": out, "n_trials": nt}
    C.save("verdicts.json", res)
    return res


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["ushrvar", "corr2160", "verdicts"]):
        r = globals()[step]()
        C.log(step, "done", r.get("verdicts", "") if isinstance(r, dict) else "")
