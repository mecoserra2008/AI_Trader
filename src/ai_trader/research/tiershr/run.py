"""MEC-TIER-SHRINK-1218 and REP-BOOKTIER-1218: the registered statistics, lines and verdicts, plus the arms (no verdict
weight). Frozen at the premise commit; refuses to start unless data/research/tiershr/premise.json passed and
bookx/streams.parquet's sha256 is unchanged. PH-TIERSTRICT-1218 runs only if the premise's D-TIERSTRICT-POWER gate allows
(it did not at the premise: see premise_strict.json).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tiershr.run [mec|rep|all]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.bktier import common as BK
from ai_trader.research.bktier import run as BKR
from ai_trader.research.bookx import streams as ST

from . import common as C

REPS = 2000
REPS_T = 1000
REPS_ARM = 500


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("premise did not pass")
    if C.sha16(ST.OUT / "streams.parquet") != BK.STREAMS_SHA:
        raise SystemExit("streams.parquet changed")
    return pr


def rule_q() -> float:
    return 0.975 if C.load("premise_slope.json")["rule"] == "q975" else 0.95


# ============================================================================ MEC-TIER-SHRINK-1218
def mec_read(so: list[C.SlopeOrigin], rng, reps: int = REPS, reps_t: int = REPS_T, x: str = "s", q: float = 0.95) -> dict:
    st = C.slope_stat(so, x)
    devs = {"famclus": C.dev_famclus(so, None, reps, rng, x), "perm": C.dev_perm(so, None, reps, rng, x),
            "origin": C.dev_origin(st["b_T"], reps, rng), "time_block": C.dev_time(so, reps_t, rng, x)}
    L = C.lines_from(st["b"], devs, q)
    return st | {"lines": L, "verdict": C.verdict(L), "haircut": 1 - st["b"], "haircut_band": [1 - L["upper"], 1 - L["lower"]]}


def sub(o: C.SlopeOrigin, keep: np.ndarray) -> C.SlopeOrigin:
    q = C.SlopeOrigin.__new__(C.SlopeOrigin)
    q.__dict__.update(o.__dict__)
    q.ok = o.ok & keep
    return q


def mec(P: BK.Panel, rng, q: float) -> dict:
    so = [C.SlopeOrigin(P, T) for T in C.ORIGINS]
    log("MEC primary")
    out = {"primary": mec_read(so, rng, q=q)}
    log("MEC", out["primary"]["b"], out["primary"]["lines"]["upper"], out["primary"]["verdict"])
    arms = {}
    arms["is_tstat"] = _arm(mec_read(so, rng, REPS_ARM, 200, x="t", q=q))
    for f in C.KEYFAMS:
        ss = [sub(o, o.fam == f) for o in so]
        ss = [s for s in ss if s.ok.sum() >= 8]
        if len(ss) >= 3:
            st = C.slope_stat(ss)
            devs = {"origin": C.dev_origin(st["b_T"], REPS_ARM, rng), "time_block": C.dev_time(ss, 200, rng)}
            L = C.lines_from(st["b"], devs, q)
            arms[f"family_{f}"] = {"n_origins": len(ss), "b": st["b"], "a": st["a"], "b_T": st["b_T"], "n_T": st["n_T"], "upper": L["upper"],
                                   "lower": L["lower"], "reading": C.verdict(L)}
    for m in (6, 24):
        sm = [C.SlopeOrigin(P, T, months=m) for T in C.ORIGINS]
        r = mec_read(sm, rng, REPS_ARM, 200, q=q)
        arms[f"fwd_{m}m"] = _arm(r) | {"note": "24-month windows overlap across origins and are truncated at 2019-06-30" if m == 24 else ""}
    arms["zero_fill_forward"] = {"b": C.slope_stat([_zf(o) for o in so])["b"], "note": "BKTIER's zero-filled scoring basis (premise fix 1 says not to use it)"}
    # tier-selected subset: pooled regression over origins (few streams per origin) and the forward / IS ratio
    s_all = np.concatenate([o.s[o.ok & o.sel] for o in so])
    y_all = np.concatenate([o.y[o.ok & o.sel] for o in so])
    arms["tier_selected"] = {"n": int(len(s_all)), "per_origin": [int((o.ok & o.sel).sum()) for o in so],
                             "b_pooled": float(C.ols(s_all, y_all)[0][0]) if len(s_all) > 2 else None,
                             "mean_is_sr": float(s_all.mean()) if len(s_all) else None, "mean_fwd_sr": float(y_all.mean()) if len(y_all) else None,
                             "ratio_fwd_over_is": float(y_all.mean() / s_all.mean()) if len(s_all) and s_all.mean() != 0 else None}
    arms["shrunk_book"] = shrunk_book(P, so, out["primary"])
    out["arms"] = arms
    out["per_origin"] = [{"T": str(o.T.date()), "n": int(o.ok.sum()), "b_T": b, "a_T": a, "is_sr_sd": float(o.s[o.ok].std(ddof=1))}
                         for o, b, a in zip(so, out["primary"]["b_T"], out["primary"]["a_T"])]
    return out


def _zf(o: C.SlopeOrigin) -> C.SlopeOrigin:
    q = C.SlopeOrigin.__new__(C.SlopeOrigin)
    q.__dict__.update(o.__dict__)
    q.y = o.y0
    q.ok = o.ok & np.isfinite(o.y0)
    return q


def _arm(r: dict) -> dict:
    return {"b": r["b"], "a": r["a"], "b_T": r["b_T"], "upper": r["lines"]["upper"], "lower": r["lines"]["lower"],
            "families": {k: {kk: v[kk] for kk in ("q05", "q95")} for k, v in r["lines"]["families"].items()}, "reading": r["verdict"]}


def shrunk_book(P: BK.Panel, so: list[C.SlopeOrigin], prim: dict) -> dict:
    """Money reading (no verdict): from 2011-07, weights proportional to max(b_prev x s_i, 0) over eligible streams (b_prev =
    the mean slope of origins whose forward windows ended before T: point in time), each stream at equal ex-ante risk, vs
    the equal-risk book of all eligible streams. Daily books on BKTIER's zero-filled basis; pooled Sharpe difference."""
    bS, bE, used = [], [], []
    for k, o in enumerate(so):
        if k == 0:
            continue
        bprev = float(np.nanmean(prim["b_T"][:k]))
        w = np.clip(bprev * np.nan_to_num(o.s), 0, None)
        F = o.origin.F
        if w.sum() <= 0:
            continue
        w = w / w.sum()
        bS.append(F @ w)
        bE.append(F.mean(1))
        used.append({"T": str(o.T.date()), "b_prev": bprev, "n_pos": int((w > 0).sum())})
    if not bS:
        return {"note": "no positive weights"}
    S_, E_ = np.concatenate(bS), np.concatenate(bE)
    return {"sr_shrunk": BK.sr(S_), "sr_equal": BK.sr(E_), "diff": BK.sr(S_) - BK.sr(E_), "origins": used}


# ============================================================================ REP-BOOKTIER-1218
def rep_read(origs: list[BK.Origin], rng, reps: int = 2000, q: float = 0.95) -> dict:
    """bktier.run.aud_read's computation (same statistic, families and verdict clauses) with the lines at quantile q
    (premise fix: q975, because the q95 rule supported in 6.5 % of common-drift worlds on these origins)."""
    mats = BK.pick_mats(origs, reps, rng)
    per, Dm, nul, bS_all, bE_all = [], 0.0, None, [], []
    for o, M in zip(origs, mats):
        W, names = BK.weight_block(o, M)
        D, nd, _ = BK.family_D(o.F @ W, names, reps)
        bS, bE = o.books()
        bS_all.append(bS)
        bE_all.append(bE)
        per.append({"T": o.T, "window": [o.a, o.b], "days": len(o.F), "E": len(o.E), "S": o.k, "sr_S": BK.sr(bS), "sr_E": BK.sr(bE), "D": D,
                    "famperm_q": [float(np.nanquantile(nd["famperm"], 1 - q)), float(np.nanquantile(nd["famperm"], q))],
                    "selected": [o.E[i] for i in o.S]})
        Dm += D / len(origs)
        nul = {f: v / len(origs) for f, v in nd.items()} if nul is None else {f: nul[f] + v / len(origs) for f, v in nd.items()}
    cb = np.zeros(reps)
    for o in origs:
        bS, bE = o.books()
        cb += (BK.boot_pair(bS, bE, reps, rng) - (BK.sr(bS) - BK.sr(bE))) / len(origs)
    nul["boot_centred"] = cb
    L = BK.lines(nul, 1 - q, q)
    srS = BK.sr(np.concatenate(bS_all))
    return {"D": Dm, "sr_S_pooled": srS, "sr_E_pooled": BK.sr(np.concatenate(bE_all)), "lines": L, "p": BK.pvals(Dm, nul),
            "verdict": BK.verdict(Dm, L, srS), "per_origin": per, "q": q, "lines_q95": BK.lines(nul), "verdict_q95_arm": BK.verdict(Dm, BK.lines(nul), srS)}


def rep(P: BK.Panel, rng) -> dict:
    q = 0.975 if C.load("premise_rep.json")["rule"] == "q975" else 0.95
    origs = [BK.Origin(P, T) for T in C.ORIGINS]
    use = [o for o in origs if o.k > 0]
    log("REP primary on", len(use), "origins, q", q)
    out = {"primary": rep_read(use, rng, q=q), "origins_dropped_S0": [str(o.T.date()) for o in origs if o.k == 0]}
    log("REP", out["primary"]["D"], out["primary"]["lines"]["hi"], out["primary"]["verdict"])
    late = [o for o in use if o.T >= pd.Timestamp("2012-07-01")]
    r = rep_read(late, rng, 1000, q)
    out["arms"] = {"origins_2012_18": {k: r[k] for k in ("D", "sr_S_pooled", "sr_E_pooled", "verdict")} | {"hi": r["lines"]["hi"], "lo": r["lines"]["lo"]}}
    return out


def main(part: str = "all") -> None:
    t0 = time.time()
    pr = gate()
    q = rule_q()
    P = BK.Panel()
    res = {"programme": "TIERSHR", "seed": C.SEED + 10, "rule_q": q, "premise_checks": pr["checks"]}
    if part in ("all", "mec"):
        res["MEC"] = mec(P, np.random.default_rng(C.SEED + 10), q)
        C.save("res_mec.json", res["MEC"])
    if part in ("all", "rep"):
        res["REP"] = rep(P, np.random.default_rng(C.SEED + 11))
        C.save("res_rep.json", res["REP"])
    log("done", f"{round(time.time() - t0)}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
