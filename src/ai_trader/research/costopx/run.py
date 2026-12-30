"""COSTOPX tests (block COSTOPX in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/costopx/premise.json exists with every check passed, and stops if an input's hash differs from the premise's.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name costopx --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costopx.run [trail trait fixset cap verdicts]
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D


def _inputs_unchanged(pr: dict) -> dict:
    from ai_trader.research.killfut import common as KC

    now = {"rep_rows_sha256": C.file_sha(D.BN_ROWS), "corr_rows_sha256": C.file_sha(D.BY_ROWS), "bn_daily_sha256": C.file_sha(D.BN_DAILY),
           "er_fund_sha256": C.file_sha(D.ER_FUND), "d_costop_era_sha256": C.file_sha(KC.OUT / "D-COSTOP-ERA.json")}
    bad = [k for k in now if now[k] != pr["inputs"][k]]
    if bad:
        raise SystemExit(f"COSTOPX: inputs differ from the premise's: {bad}")
    return now


def _mx(*p):
    q = [x for x in p if x is not None]
    return max(q) if q and len(q) == len(p) else None


# ======================================================================================================= MEC-COSTOP-TRAIL
def venue_cells(venue: str, seed: int, crypto_only: bool = True, weeks: int = 52) -> dict:
    df = D.rows(venue, crypto_only=crypto_only)
    A = D.per_origin(df)
    o = A["o"]
    lo, hi = (C.BN_IS if venue == "bn" else C.BY_IS)
    hlo, hhi = (C.BN_HO if venue == "bn" else C.BY_HO)
    blks = C.blocks(int(o.min()), lo, hi)
    out = {}
    if weeks == 52:
        for era, bl in (("A", [b for b in blks if b[0] < C.SEG_SPLIT]), ("B", [b for b in blks if b[0] >= C.SEG_SPLIT])):
            out[era] = C.trail_cell(*D.agg_arrays(A), bl, seed + (0 if era == "A" else 1))
        out["HO"] = C.ho_cell(*D.agg_arrays(A), hlo, hhi, seed + 2)
    else:
        # arm: another trailing length (forecast and MAE only; the registered statistic is the 52-week one)
        for era, bl in (("A", [b for b in blks if b[0] < C.SEG_SPLIT]), ("B", [b for b in blks if b[0] >= C.SEG_SPLIT])):
            e = []
            for s, t in bl:
                Y, ny = C.window_ratio(*D.agg_arrays(A), s, t)
                F, _ = C.trailing(*D.agg_arrays(A), s, weeks)
                if ny >= C.MIN_BLOCK_ORIGINS and F > 0 and Y > 0:
                    e.append(math.log(F / Y))
            out[era] = {"n": len(e), "mean_e": float(np.mean(e)) if e else None, "mae": float(np.mean(np.abs(e))) if e else None}
    return out


def trail() -> dict:
    pr = C.gate()
    inputs = _inputs_unchanged(pr)
    cells = {"bn": venue_cells("bn", C.SEED + 100), "by": venue_cells("by", C.SEED + 110)}
    is_cells = [cells[v][e] for v in ("bn", "by") for e in ("A", "B")]
    ho_cells = [cells[v]["HO"] for v in ("bn", "by")]
    ip = all(c["pass"] for c in is_cells)
    ic = any(c["contra"] for c in is_cells)
    hp = all(c["pass"] for c in ho_cells)
    hc = any(c["contra"] for c in ho_cells)
    vi, vh, ov = C.std_verdict(ip, ic, hp, hc)
    res = {"inputs": inputs, "cells": cells, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
           "decisive_p_is": _mx(*(c["decisive_p"] for c in is_cells)), "decisive_p_ho": _mx(*(c["decisive_p"] for c in ho_cells))}
    res["decisive_p"] = _mx(res["decisive_p_is"], res["decisive_p_ho"])
    res["decisive_p_analytic"] = _mx(*(c["interval"].get("p_band_t") for c in is_cells))
    C.log("MEC-COSTOP-TRAIL", ov, {f"{v}_{e}": (round(cells[v][e]["interval"].get("mean") or float("nan"), 3), cells[v][e]["pass"], cells[v][e]["contra"],
                                               round(cells[v][e]["mae_trail"] or float("nan"), 3), round(cells[v][e]["mae_exp"] or float("nan"), 3))
                                   for v in ("bn", "by") for e in ("A", "B")},
          {v: (round(cells[v]["HO"].get("e_trail", float("nan")), 3), cells[v]["HO"].get("ci90"), cells[v]["HO"]["pass"]) for v in ("bn", "by")})
    C.save("res_trail.json", res)
    arms = {"parent_full_rows": {v: venue_cells(v, C.SEED + 120, crypto_only=False) for v in ("bn", "by")},
            "trail_26w": {v: venue_cells(v, 0, weeks=26) for v in ("bn", "by")}, "trail_104w": {v: venue_cells(v, 0, weeks=104) for v in ("bn", "by")}}
    # HO split 13 + 7 origins (descriptive)
    split = {}
    for v in ("bn", "by"):
        A = D.per_origin(D.rows(v))
        hlo, hhi = (C.BN_HO if v == "bn" else C.BY_HO)
        F, _ = C.trailing(*D.agg_arrays(A), hlo, 52)
        mid = hlo + 13 * C.WEEK
        split[v] = {k: {"Y": C.window_ratio(*D.agg_arrays(A), a, b)[0], "F": F} for k, (a, b) in (("first13", (hlo, mid)), ("last7", (mid, hhi)))}
    arms["ho_split"] = split
    res["arms"] = arms
    C.save("res_trail.json", res)
    return res


# ======================================================================================================= TRT-COSTOP-XR
def trait() -> dict:
    pr = C.gate()
    _inputs_unchanged(pr)
    bn = D.rows("bn")
    rows = {}
    for k, row in enumerate(("R1", "R2")):
        t = D.trt_table(bn, row)
        if t["symbol"].to_list() != pr["trt_units"][row]:
            raise SystemExit(f"TRT-COSTOP-XR: {row} units differ from the premise's")
        g1, X1, g2, X2 = D.trt_xy(t, "rate", D.CONTROLS)
        prim = C.trt_test(g1, X1, g2, X2, C.SEED + 200 + 10 * k)
        arms = {}
        a = D.trt_xy(t, "rate", D.CONTROLS_SPEC)
        arms["ideation_controls"] = C.trt_test(*a, C.SEED + 201 + 10 * k)
        a = D.trt_xy(t, "win_share", D.CONTROLS)
        arms["window_share_outcome"] = C.trt_test(*a, C.SEED + 202 + 10 * k)
        a = D.trt_xy(t, "rate", ("lsig", "lturn", "mean_corr"))
        arms["corr_without_class_share"] = C.trt_test(*a, C.SEED + 203 + 10 * k)
        for nm, v in arms.items():
            v["own_label"] = "passes" if v["pass"] else ("fails" if v["fail"] else "neither")
        pooled = {"mean_rate_1": float(np.mean(g1)), "mean_rate_2": float(np.mean(g2)), "median_orig": [float(t["n_orig_1"].median()), float(t["n_orig_2"].median())]}
        rows[row] = {"n_units": t.height, "units": t["symbol"].to_list(), "primary": prim, "arms": arms, "pooled": pooled, "pass": prim["pass"], "fail": prim["fail"]}
        C.log(f"TRT-COSTOP-XR {row}: n {t.height} rho {prim.get('rho')} p {prim.get('decisive_p')} pass {prim['pass']} fail {prim['fail']}",
              {nm: round(v.get("rho") or float("nan"), 3) for nm, v in arms.items()})
    vi, vh, ov = C.std_verdict(rows["R1"]["pass"], rows["R1"]["fail"], rows["R2"]["pass"], rows["R2"]["fail"])
    res = {"rows": rows, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
           "decisive_p": _mx(rows["R1"]["primary"]["decisive_p"], rows["R2"]["primary"]["decisive_p"]),
           "decisive_p_analytic": _mx(rows["R1"]["primary"]["decisive_p_analytic"], rows["R2"]["primary"]["decisive_p_analytic"])}
    C.save("res_trait.json", res)
    return res


# ======================================================================================================= D-COSTOP-FIXSET
def _frozen_labels(df: pl.DataFrame, coins: list[str], lo: int, hi: int) -> dict:
    q = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & pl.col("symbol").is_in(coins) & pl.col("stress_corr").is_not_null() & ~pl.col("unknown"))
    g = q.group_by("symbol").agg(pl.col("btc_beta").cast(pl.Float64).mean().alias("b"))
    return {s: bool(b >= 0.5) for s, b in zip(g["symbol"].to_list(), g["b"].to_list(), strict=True)}


def _ratio_se(df: pl.DataFrame, lo: int, hi: int, seed: int, B: int = 1000) -> tuple[float, float, int]:
    from ai_trader.research.stresscorr import common as SC

    A = D.per_origin(df, lo, hi)
    a, b, c, d = A["cn"], A["dn"], A["cb"], A["db"]
    T = len(a)
    r = C.ratio_of(a, b, c, d)
    if T < 5 or not r > 0:
        return r, float("nan"), T
    L = SC.block_len(T)
    rng = np.random.default_rng(seed)
    x = np.array([C.ratio_of(a[ix], b[ix], c[ix], d[ix]) for ix in (SC.circ_block_index(T, L, rng) for _ in range(B))])
    x = x[np.isfinite(x) & (x > 0)]
    return r, float(np.std(np.log(x), ddof=1)), T


def fixset() -> dict:
    pr = C.gate()
    _inputs_unchanged(pr)
    out = {}
    for venue in ("bn", "by"):
        e0 = C.BN_IS[0] if venue == "bn" else C.BY_IS[0]
        eras = {"E1_2021_22": (e0, C.ms(2023, 1, 1)), "E2_2023_24": (C.ms(2023, 1, 1), C.ms(2025, 1, 1)),
                "E3_2025_26H1": (C.ms(2025, 1, 1), (C.BN_IS if venue == "bn" else C.BY_IS)[1]), "HO": (C.BN_HO if venue == "bn" else C.BY_HO)}
        df = D.rows(venue)
        full = D.rows(venue, crypto_only=False)
        sets = [set(df.filter((pl.col("origin") >= a) & (pl.col("origin") < b) & pl.col("stress_corr").is_not_null())["symbol"].unique().to_list())
                for a, b in list(eras.values())[:3]]
        fixed = sorted(set.intersection(*sets))
        lab = _frozen_labels(df, fixed, *eras["E1_2021_22"])
        fro = df.filter(pl.col("symbol").is_in(fixed)).with_columns(
            pl.col("symbol").replace_strict(lab, default=None, return_dtype=pl.Boolean).alias("btc_beta"), pl.lit(False).alias("unknown"))
        tab = {}
        for k, (nm, (a, b)) in enumerate(eras.items()):
            r_all = _ratio_se(df, a, b, C.SEED + 300 + k)
            r_fix = _ratio_se(df.filter(pl.col("symbol").is_in(fixed)), a, b, C.SEED + 310 + k)
            r_frz = _ratio_se(fro, a, b, C.SEED + 320 + k)
            r_ent = _ratio_se(df.filter(~pl.col("symbol").is_in(fixed)), a, b, C.SEED + 330 + k)
            r_full = _ratio_se(full, a, b, C.SEED + 340 + k)
            q = df.filter((pl.col("origin") >= a) & (pl.col("origin") < b) & pl.col("stress_corr").is_not_null() & ~pl.col("btc_beta"))
            tab[nm] = {"all": r_all, "fixed_live_labels": r_fix, "fixed_frozen_labels": r_frz, "entrants": r_ent, "parent_full_rows": r_full,
                       "share_non_btc_beta_coin_origins_from_entrants": float((~q["symbol"].is_in(fixed)).mean()) if q.height else None,
                       "fixed_share_btc_beta": float(df.filter((pl.col("origin") >= a) & (pl.col("origin") < b) & pl.col("symbol").is_in(fixed)
                                                              & pl.col("stress_corr").is_not_null() & ~pl.col("unknown"))["btc_beta"].mean())}
        ln = (lambda x: math.log(x) if x and x > 0 else float("nan"))
        e1 = tab["E1_2021_22"]
        split = {}
        for nm in ("E2_2023_24", "E3_2025_26H1", "HO"):
            t = tab[nm]
            tot = ln(t["all"][0]) - ln(e1["all"][0])
            within = ln(t["fixed_live_labels"][0]) - ln(e1["fixed_live_labels"][0])
            within_frozen = ln(t["fixed_frozen_labels"][0]) - ln(e1["fixed_frozen_labels"][0])
            split[nm] = {"total": tot, "within_fixed_set": within, "composition": tot - within, "within_frozen_labels": within_frozen,
                         "relabelling": within - within_frozen,
                         "within_se": math.sqrt(t["fixed_live_labels"][1] ** 2 + e1["fixed_live_labels"][1] ** 2),
                         "share_of_total_within": within / tot if tot else None,
                         "pegged_tokens_ln_effect": ln(t["parent_full_rows"][0]) - ln(t["all"][0])}
        out[venue] = {"fixed": fixed, "n_fixed": len(fixed), "frozen_labels_btc_beta": sum(lab.values()), "eras": tab, "shift_share_vs_E1": split}
        C.log(f"D-COSTOP-FIXSET {venue}: fixed {len(fixed)}", {k: (round(v["total"], 3), round(v["within_fixed_set"], 3), round(v["composition"], 3),
                                                                 round(v["relabelling"], 3), round(v["pegged_tokens_ln_effect"], 3)) for k, v in split.items()})
    out["result"] = "descriptive"
    C.save("res_fixset.json", out)
    return out


# ======================================================================================================= D-COSTOP-CAP
CAP_MAX = 3            # config/risk.yaml max_positions_per_cluster (read, not changed)


def class_at_entry(er: pl.DataFrame) -> np.ndarray:
    """btc_beta class of each entry's symbol at the latest Monday origin <= entry: Binance rows first, Bybit rows second; a symbol
    with no row (or unknown) counts as btc_beta (the live rule's 'unknown')."""
    out = np.ones(er.height, bool)
    known = np.zeros(er.height, bool)
    for venue in ("bn", "by"):
        df = D.rows(venue).select("origin", "symbol", "btc_beta", "unknown").sort("origin")
        x = er.with_row_index("i").select("i", "symbol", (pl.col("entry_ms") // C.DAY * C.DAY).alias("e")).sort("e")
        j = x.join_asof(df.rename({"origin": "e"}), on="e", by="symbol", strategy="backward", tolerance=8 * C.DAY)
        j = j.filter(pl.col("btc_beta").is_not_null()).sort("i")
        idx = j["i"].to_numpy()
        new = idx[~known[idx]]
        sel = ~known[idx]
        out[new] = (j["btc_beta"].to_numpy() | j["unknown"].to_numpy())[sel]
        known[new] = True
    return out


def stress_at_entry(er: pl.DataFrame, ts: np.ndarray, st: np.ndarray, hours: int) -> np.ndarray:
    """Any BTC stress hour among the `hours` 1h bars that closed by the entry (bars opening in [entry - hours h, entry))."""
    cs = np.r_[0, np.cumsum(st.astype(int))]
    e = er["entry_ms"].to_numpy().astype(np.int64)
    hi = np.searchsorted(ts, e, "left")
    lo = np.searchsorted(ts, e - hours * C.H1, "left")
    return (cs[hi] - cs[lo]) > 0


def replay(er: pl.DataFrame, beta: np.ndarray, stress: np.ndarray, w_non, live: bool = True) -> np.ndarray:
    """Sequential replay in entry order (one sleeve): kept[i] False when blocked. live: the btc_beta cluster holds at most CAP_MAX open
    same-direction positions. Stress cap (w_non not None): when the entry is in stress, open same-direction positions load the cluster
    with weight 1 (btc_beta) or w_non (others; a scalar or a per-entry array); the entry is blocked if load + its weight > CAP_MAX."""
    o = np.argsort(er["entry_ms"].to_numpy(), kind="stable")
    en, ex, sd = (er[c].to_numpy() for c in ("entry_ms", "exit_ms", "side"))
    kept = np.zeros(er.height, bool)
    open_ = []
    for i in o:
        open_ = [j for j in open_ if ex[j] > en[i]]
        same = [j for j in open_ if sd[j] == sd[i]]
        ok = True
        if live and beta[i] and sum(beta[j] for j in same) >= CAP_MAX:
            ok = False
        if ok and w_non is not None and stress[i]:
            wn = w_non[i] if isinstance(w_non, np.ndarray) else w_non
            load = sum(1.0 if beta[j] else wn for j in same)
            if load + (1.0 if beta[i] else wn) > CAP_MAX + 1e-12:
                ok = False
        if ok:
            kept[i] = True
            open_.append(i)
    return kept


def sleeve_stats(er: pl.DataFrame, kept: np.ndarray, lo: int, hi: int) -> dict:
    x = er.filter(pl.Series(kept) & (pl.col("exit_ms") >= lo) & (pl.col("exit_ms") < hi))
    days = np.arange(lo // C.DAY, (hi - 1) // C.DAY + 1)
    d = np.zeros(len(days))
    if x.height:
        k = (x["exit_ms"].to_numpy() // C.DAY - days[0]).astype(int)
        np.add.at(d, k, x["R"].to_numpy())
    sh = float(d.mean() / d.std(ddof=1) * math.sqrt(365)) if d.std(ddof=1) > 0 else None
    eq = np.cumsum(d)
    return {"trades": x.height, "sum_R": float(d.sum()), "mean_R": float(x["R"].mean()) if x.height else None, "sharpe_daily_ann": sh,
            "max_dd_R": float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]))}


def cap() -> dict:
    pr = C.gate()
    _inputs_unchanged(pr)
    er = D.er_fund().sort("entry_ms")
    ts, st = D.btc_stress_hours()
    beta = class_at_entry(er)
    s24 = stress_at_entry(er, ts, st, 24)
    s1 = stress_at_entry(er, ts, st, 1)
    # trailing 52-week Bybit ratio known at each entry (clipped to [0, 1])
    A = D.per_origin(D.rows("by"))
    tr = np.array([C.trailing(*D.agg_arrays(A), int(e), 52)[0] for e in er["entry_ms"].to_numpy()])
    tr = np.clip(np.where(np.isfinite(tr), tr, 1.0), 0, 1)
    eras = {"2021_22": (C.ms(2021, 1, 1), C.ms(2023, 1, 1)), "2023_24": (C.ms(2023, 1, 1), C.ms(2025, 1, 1)),
            "2025_26H1": (C.ms(2025, 1, 1), C.CUT), "HO": (C.CUT, C.ms(2027, 1, 1)), "all": (C.ms(2020, 1, 1), C.ms(2027, 1, 1))}
    variants = {"none": (None, False), "live": (None, True), "stress_w1.00": (1.0, True), "stress_w0.90": (0.9, True), "stress_w0.76": (0.76, True),
                "stress_w0.63": (0.63, True), "stress_trailing": ("trail", True)}
    out = {"entries": er.height, "btc_beta_share": float(beta.mean()), "stress24_share": float(s24.mean()), "stress1_share": float(s1.mean()), "sleeves": {}}
    for spec in sorted(er["spec"].unique().to_list()):
        m = (er["spec"] == spec).to_numpy()
        x = er.filter(pl.Series(m))
        b_, s_, t_ = beta[m], s1[m], tr[m]          # registered: the entry's previous 1h bar is a BTC stress hour (H-AUD-CORR's clock)
        kept = {}
        for nm, (w, live) in variants.items():
            kept[nm] = replay(x, b_, s_, t_ if w == "trail" else w, live) if nm != "none" else np.ones(x.height, bool)
        kept["arm_stress24h_w1.00"] = replay(x, b_, s24[m], 1.0, True)   # arm: any stress hour in the 24 h before entry
        res = {}
        for nm, k in kept.items():
            blk = kept["live"] & ~k
            res[nm] = {"kept": int(k.sum()), "blocked_vs_live": int(blk.sum()), "blocked_vs_live_mean_R": float(x.filter(pl.Series(blk))["R"].mean()) if blk.any() else None,
                       "by_era": {e: sleeve_stats(x, k, a, b) for e, (a, b) in eras.items()}}
        out["sleeves"][spec] = res
        C.log(f"D-COSTOP-CAP spec {spec}:", {nm: (v["kept"], v["blocked_vs_live"], round(v["blocked_vs_live_mean_R"], 3) if v["blocked_vs_live_mean_R"] is not None else None,
                                                 round(v["by_era"]["all"]["sharpe_daily_ann"] or float("nan"), 3)) for nm, v in res.items()})
    out["not_run"] = "v1c' coin replay (the book's own composition) was not run in this window; the WS16 sleeves are the cap's main users"
    out["result"] = "descriptive"
    C.save("res_cap.json", out)
    return out


# ======================================================================================================= verdicts
def verdicts() -> dict:
    from ai_trader.research import ledger

    t, r = C.load("res_trail.json"), C.load("res_trait.json")
    p_raw = {"MEC-COSTOP-TRAIL": t["decisive_p"], "TRT-COSTOP-XR": r["decisive_p"]}
    pa_raw = {"MEC-COSTOP-TRAIL": t["decisive_p_analytic"], "TRT-COSTOP-XR": r["decisive_p_analytic"]}
    nt = {}
    for fam in ("DESKAUD", "TRAIT", "PROGRAM"):
        lf = ledger.family_of(fam) if fam != "PROGRAM" else "PROGRAM"
        nt[fam] = {"ledger_family": lf, "n": ledger.n_trials(lf)}
    hall, halla = C.holm(p_raw), C.holm(pa_raw)
    ids = {}
    for hid, res in (("MEC-COSTOP-TRAIL", t), ("TRT-COSTOP-XR", r)):
        fam = C.FAMILY[hid]
        ids[hid] = {"verdicts": res["segment_verdicts"] | {"overall": res["verdict"]}, "decisive_p": p_raw[hid], "decisive_p_analytic": pa_raw[hid],
                    "holm_all": hall[hid], "holm_all_analytic": halla[hid], "ledger_family": nt[fam]["ledger_family"],
                    "sidak": {"family": C.sidak(p_raw[hid], nt[fam]["n"]), "family_analytic": C.sidak(pa_raw[hid], nt[fam]["n"]),
                              "program": C.sidak(p_raw[hid], nt["PROGRAM"]["n"])}}
    out = {"ids": ids, "n_trials": nt}
    C.save("verdicts.json", out)
    C.log("verdicts", {k: v["verdicts"] for k, v in ids.items()}, nt)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:] or ["trail", "trait", "fixset", "cap", "verdicts"]:
        {"trail": trail, "trait": trait, "fixset": fixset, "cap": cap, "verdicts": verdicts}[p]()
