"""ACFR part 1 analysis: pooled within-regime ACF with Driscoll-Kraay / Taylor / Bartlett SEs, Q-statistics, Wald equality
across regime values, IS-largest contrasts carried to the holdout, the stationary-bootstrap cross-check, PACF summaries.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.p1_analyse

-> data/research/acfr/res/p1.json
"""

from __future__ import annotations

import itertools
import json
import math
import sys

import numpy as np

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import part1 as P
from ai_trader.research.acfr import stats as S

RES = D.OUT / "res"
FREQS = ("5m", "15m", "1h", "4h", "1d")
VOL_SERIES = ("absr", "r2", "absz", "lrv")
LAG_RET = max(S.nw_auto(2000), 7)
LAG_VOL = 20
MIN_PAIRS = {"llm_in_sample": 2000, "clean_holdout": 200}
SEGS = P.SEGS
FAMS = ("all", "g1", "g2", "g3", "g4", "g5", "g6", "g7")


def load(freq: str, series: str):
    z = np.load(P.OUT / f"{freq}_{series}.npz", allow_pickle=False)
    d = {k: z[k] for k in z.files}
    z.close()
    for k in ("A", "B", "T2", "N"):
        d[k] = d[k].astype(np.float64)
    return d


def seg_days(seg: str) -> np.ndarray:
    return P.IS_DAYS if seg == "llm_in_sample" else ~P.IS_DAYS


def stat_cell(d: dict, iv: int, seg: str, lags: list[int], lag_nw: int) -> dict:
    """Q = sum_{k in lags} rho_k with its influence series (days in seg)."""
    m = seg_days(seg)
    psi = np.zeros(m.sum())
    q = 0.0
    for k in lags:
        A, B = d["A"][iv, k - 1, m], d["B"][iv, k - 1, m]
        b = B.sum()
        if b <= 0:
            return {"q": float("nan"), "psi": None, "n": 0}
        r = A.sum() / b
        q += r
        psi += (A - r * B) / b
    se = math.sqrt(max(S.nw_cov(psi[:, None], lag_nw)[0, 0], 0.0))
    return {"q": float(q), "se": float(se), "psi": psi, "n": int(d["N"][iv, lags[0] - 1, m].sum())}


def acf_table(d: dict, seg: str, lag_nw: int, ret: bool) -> dict:
    m = seg_days(seg)
    out = {}
    for iv, val in enumerate(d["values"]):
        N = d["N"][iv][:, m].sum(1)
        if N[0] < MIN_PAIRS[seg] / 10:
            continue
        rho, dk, tay = [], [], []
        for k in range(1, P.KMAX + 1):
            A, B = d["A"][iv, k - 1, m], d["B"][iv, k - 1, m]
            r, se = S.dk_se(A, B, lag_nw)
            rho.append(r)
            dk.append(se)
            tay.append(S.taylor_se(d["T2"][iv, k - 1, m], B) if ret else float("nan"))
        rho, dk = np.array(rho), np.array(dk)
        q5 = stat_cell(d, iv, seg, list(range(1, 6)), lag_nw)
        q20 = stat_cell(d, iv, seg, list(range(1, 21)), lag_nw)
        At, Bt = d["At"][:, iv, 0, SEGS.index(seg)], d["Bt"][:, iv, 0, SEGS.index(seg)]
        ok = Bt > 0
        per = At[ok] / Bt[ok]
        out[str(val)] = {"n": N.tolist(), "rho": rho.tolist(), "se_dk": dk.tolist(), "se_taylor": tay,
                         "se_bartlett": (1 / np.sqrt(np.maximum(N, 1))).tolist(),
                         "pacf_dl": S.durbin_levinson(rho[:10]).tolist() if np.isfinite(rho[:10]).all() else None,
                         "q5": q5["q"], "q5_se": q5.get("se"), "q20": q20["q"], "q20_se": q20.get("se"),
                         "rho1_assets": {"n": int(ok.sum()), "mean": float(per.mean()) if ok.any() else None,
                                         "sd": float(per.std(ddof=1)) if ok.sum() > 2 else None,
                                         "share_pos": float((per > 0).mean()) if ok.any() else None}}
    return out


def family_test(d: dict, fam: str, stat: str, lag_nw: int) -> dict | None:
    """Wald equality across the family's values (IS), the IS-largest pairwise contrast and its HO one-sided test."""
    vals = [i for i, v in enumerate(d["values"]) if str(v).startswith(fam + ":")]
    lags = [1] if stat == "rho1" else list(range(1, 6 if stat == "q5" else 21))
    res = {}
    for seg in SEGS:
        cells = {}
        for iv in vals:
            m = seg_days(seg)
            if d["N"][iv, 0, m].sum() < MIN_PAIRS[seg]:
                continue
            c = stat_cell(d, iv, seg, lags, lag_nw)
            if c["psi"] is not None and np.isfinite(c["q"]):
                cells[iv] = c
        res[seg] = cells
    isc = res["llm_in_sample"]
    if len(isc) < 2:
        return None
    ks = sorted(isc)
    w = S.wald_equal(np.array([isc[k]["q"] for k in ks]), np.column_stack([isc[k]["psi"] for k in ks]), lag_nw)
    best, bd = None, -1.0
    for a, b in itertools.combinations(ks, 2):
        if abs(isc[a]["q"] - isc[b]["q"]) > bd:
            bd, best = abs(isc[a]["q"] - isc[b]["q"]), (a, b)
    a, b = best
    if isc[a]["q"] < isc[b]["q"]:
        a, b = b, a                                                      # contrast a - b > 0 in IS
    cis = S.contrast(isc[a]["q"], isc[b]["q"], isc[a]["psi"], isc[b]["psi"], lag_nw)
    hoc = res["clean_holdout"]
    cho = None
    if a in hoc and b in hoc:
        cho = S.contrast(hoc[a]["q"], hoc[b]["q"], hoc[a]["psi"], hoc[b]["psi"], lag_nw)
    who = None
    hk = sorted(hoc)
    if len(hk) >= 2:
        who = S.wald_equal(np.array([hoc[k]["q"] for k in hk]), np.column_stack([hoc[k]["psi"] for k in hk]), lag_nw)
    return {"values": {str(d["values"][k]): {"IS": isc[k]["q"], "IS_se": isc[k]["se"],
                                             "HO": hoc[k]["q"] if k in hoc else None,
                                             "HO_se": hoc[k]["se"] if k in hoc else None} for k in ks},
            "wald_IS": w, "wald_HO": who, "pair": [str(d["values"][a]), str(d["values"][b])], "contrast_IS": cis,
            "contrast_HO": cho, "idx": [int(a), int(b)]}


def boot_check(d: dict, a: int, b: int, seg: str, mean_block: float, B: int = 499) -> dict:
    m = seg_days(seg)
    return S.boot_rho_diff(d["A"][a, 0, m], d["B"][a, 0, m], d["A"][b, 0, m], d["B"][b, 0, m], mean_block, B=B, seed=7)


def run() -> dict:
    RES.mkdir(parents=True, exist_ok=True)
    out: dict = {"acf": {}, "tests": {}, "bartlett_disagree": {}}
    for fq in FREQS:
        for se in P.SERIES:
            p = P.OUT / f"{fq}_{se}.npz"
            if not p.exists():
                continue
            d = load(fq, se)
            ret = se in P.RET_SERIES
            lag_nw = LAG_VOL if se in VOL_SERIES else LAG_RET
            key = f"{fq}|{se}"
            out["acf"][key] = {seg: acf_table(d, seg, lag_nw, ret) for seg in SEGS}
            # Bartlett vs DK disagreement (lags 1..20, all cells): significance at 5 % two-sided
            dis, tot = 0, 0
            for seg in SEGS:
                for v, c in out["acf"][key][seg].items():
                    for r, s1, nb in zip(c["rho"], c["se_dk"], c["n"]):
                        if not (np.isfinite(r) and np.isfinite(s1)) or nb < 100:
                            continue
                        tot += 1
                        dis += int((abs(r) > 1.96 * s1) != (abs(r) > 1.96 / math.sqrt(nb)))
            out["bartlett_disagree"][key] = {"share": dis / max(tot, 1), "n_cells": tot}
            for fam in FAMS[1:]:
                for stat in ("rho1", "q5", "q20"):
                    if stat == "q20" and se not in VOL_SERIES:
                        continue
                    if stat == "q5" and se in VOL_SERIES:
                        continue
                    t = family_test(d, fam, stat, lag_nw)
                    if t is None:
                        continue
                    if se in ("z", "lrv", "f_ds") and stat in ("rho1",):
                        a, b = t["idx"]
                        mb = 1.0 if se in ("z", "f_ds") else 1.0
                        t["boot_IS"] = boot_check(d, a, b, "llm_in_sample", mb)
                        if se == "lrv":
                            t["boot_IS_block20"] = boot_check(d, a, b, "llm_in_sample", 20.0)
                    out["tests"][f"{key}|{fam}|{stat}"] = t
            print(key, "done", flush=True)
            del d
    (RES / "p1.json").write_text(json.dumps(out, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)),
                                 encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
    sys.exit(0)
