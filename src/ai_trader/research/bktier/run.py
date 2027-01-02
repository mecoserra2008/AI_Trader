"""AUD-BOOKTIER-WF and OVL-BOOKX-ROBFILT: the registered statistics, lines and verdicts, plus the arms (no verdict weight).
Frozen at the premise commit; refuses to start unless data/research/bktier/premise.json passed and the stream files'
sha256 are unchanged (RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bktier.run
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ai_trader.research.bookx import book as B
from ai_trader.research.bookx import streams as ST

from . import common as C

REPS = 2000
REPS_ARM = 1000
REPS_RF = 1000
EARLY = ("COTX", "XTA", "TRENDSR")                  # families whose designs lean on long histories (IDEATION-26 caveat)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("premise did not pass")
    s1 = C.sha_file(ST.OUT / "streams.parquet")[:16]
    if s1 != C.STREAMS_SHA:
        raise SystemExit(f"streams.parquet changed: {s1}")
    return pr


# ============================================================================ AUD-BOOKTIER-WF
def aud_read(origs: list[C.Origin], rng, reps: int = REPS, boot: bool = True) -> dict:
    """Mean D over origins, the selected book's pooled forward Sharpe, the families' lines and p, and the verdict."""
    mats = C.pick_mats(origs, reps, rng)
    per, Dm, nul = [], 0.0, None
    bS_all, bE_all = [], []
    for o, M in zip(origs, mats):
        W, names = C.weight_block(o, M)
        D, nd, s0 = C.family_D(o.F @ W, names, reps)
        bS, bE = o.books()
        bS_all.append(bS)
        bE_all.append(bE)
        per.append({"T": o.T, "window": [o.a, o.b], "days": len(o.F), "E": len(o.E), "S": o.k, "sr_S": C.sr(bS), "sr_E": C.sr(bE), "D": D,
                    "random_q05": float(np.nanquantile(nd["random"], 0.05)), "random_q95": float(np.nanquantile(nd["random"], 0.95)),
                    "p_random": float((nd["random"] >= D).mean()), "selected": [o.E[i] for i in o.S]})
        Dm += D / len(origs)
        nul = {f: v / len(origs) for f, v in nd.items()} if nul is None else {f: nul[f] + v / len(origs) for f, v in nd.items()}
    if boot:
        cb = np.zeros(reps)
        for o in origs:
            bS, bE = o.books()
            cb += (C.boot_pair(bS, bE, reps, rng) - (C.sr(bS) - C.sr(bE))) / len(origs)
        nul["boot_centred"] = cb
    L = C.lines(nul)
    srS = C.sr(np.concatenate(bS_all))
    return {"D": Dm, "sr_S_pooled": srS, "sr_E_pooled": C.sr(np.concatenate(bE_all)), "lines": L, "p": C.pvals(Dm, nul),
            "verdict": C.verdict(Dm, L, srS), "per_origin": per}


def hrp_D(P: C.Panel, o: C.Origin) -> float:
    """Arm: HRP weights (bookx.book.hrp_weights, trailing 156 weekly sums of the scaled streams before T) for S and E."""
    i = P.pos(o.T)
    X = P.X[max(0, i - 156 * 7):i][:, o.cols] / o.scale[None, :]
    wk = pd.DataFrame(np.nan_to_num(X), index=P.idx[max(0, i - 156 * 7):i]).resample("W-SUN").sum().to_numpy()

    def book(ix):
        if len(ix) == 0:
            return np.zeros(len(o.F))
        C_ = np.cov(wk[:, ix].T) if len(ix) > 1 else np.array([[wk[:, ix].var()]])
        w = B.hrp_weights(C_)
        return o.F[:, ix] @ w
    return C.sr(book(o.S)) - C.sr(book(np.arange(len(o.E))))


def sub_origin(o: C.Origin, keep: np.ndarray) -> C.Origin:
    """A copy of an origin restricted to the E columns in `keep` (boolean over E)."""
    q = C.Origin.__new__(C.Origin)
    idx = np.where(keep)[0]
    remap = {j: n for n, j in enumerate(idx)}
    q.T, q.scr, q.a, q.b = o.T, o.scr, o.a, o.b
    q.E = [o.E[j] for j in idx]
    q.cols, q.scale, q.fam, q.mu_is = o.cols[idx], o.scale[idx], o.fam[idx], o.mu_is[idx]
    q.S = np.array([remap[j] for j in o.S if j in remap], dtype=int)
    q.F = o.F[:, idx]
    return q


def aud(P: C.Panel, rng) -> dict:
    out = {}
    IS = [C.Origin(P, T) for T in C.ORIGINS_IS]
    HO = [C.Origin(P, C.ORIGIN_HO)]
    log("AUD primary")
    out["IS"] = aud_read(IS, rng)
    out["HO"] = aud_read(HO, rng)
    log("AUD", out["IS"]["D"], out["IS"]["verdict"], "HO", out["HO"]["D"], out["HO"]["verdict"])
    arms = {}
    for rule in ("R05s", "R15io"):
        o1 = [C.Origin(P, T, rule=rule, scr=o.scr) for T, o in zip(C.ORIGINS_IS, IS)]
        if all(o.k for o in o1):
            arms[rule] = _arm(aud_read(o1, rng, REPS_ARM))
    o1 = [C.Origin(P, T, rule="TOPK", scr=o.scr, k=o.k) for T, o in zip(C.ORIGINS_IS, IS)]
    arms["TOPK_matched"] = _arm(aud_read(o1, rng, REPS_ARM))
    # the p rule against top-k by IS Sharpe at the same count: paired per-origin difference
    arms["R15s_minus_TOPK"] = {"mean": float(np.mean([a["D"] - b["D"] for a, b in zip(out["IS"]["per_origin"], arms["TOPK_matched"]["per_origin"])]))}
    for mths in (6, 24):
        o1 = [C.Origin(P, T, months=mths, scr=o.scr) for T, o in zip(C.ORIGINS_IS, IS)]
        arms[f"fwd_{mths}m"] = _arm(aud_read(o1, rng, REPS_ARM, boot=(mths == 6)))
    arms["HRP"] = {"per_origin_D": [hrp_D(P, o) for o in IS]}
    arms["HRP"]["mean_D"] = float(np.mean(arms["HRP"]["per_origin_D"]))
    Pu = C.Panel(drop=())
    o1 = [C.Origin(Pu, T) for T in C.ORIGINS_IS]
    arms["U323"] = _arm(aud_read(o1, rng, REPS_ARM))
    del Pu
    fam = {}
    for f in sorted({x for o in IS for x in o.fam}):
        subs = [sub_origin(o, o.fam == f) for o in IS]
        subs = [s for s in subs if s.k and len(s.E) > s.k]
        if len(subs) >= 3:
            r = aud_read(subs, rng, REPS_ARM)
            fam[f] = {"n_origins": len(subs), "D": r["D"], "sr_S_pooled": r["sr_S_pooled"], "random_q95": r["lines"]["families"]["random"]["q95"],
                      "p_random": r["p"]["random"], "lines_hi": r["lines"]["hi"], "lines_lo": r["lines"]["lo"]}
    arms["per_family"] = fam
    for name, keep in (("early_families", lambda o: np.isin(o.fam, EARLY)), ("late_families", lambda o: ~np.isin(o.fam, EARLY))):
        subs = [sub_origin(o, keep(o)) for o in IS]
        subs = [s for s in subs if s.k and len(s.E) > s.k]
        if subs:
            arms[name] = _arm(aud_read(subs, rng, REPS_ARM)) | {"n_origins": len(subs)}
    arms["XVB"] = "not computable: no XVB stream has 36 months of history before any origin's pseudo-holdout (premise)"
    out["arms"] = arms
    return out


def _arm(r: dict) -> dict:
    return {"D": r["D"], "sr_S_pooled": r["sr_S_pooled"], "hi": r["lines"]["hi"], "lo": r["lines"]["lo"],
            "q95": {f: v["q95"] for f, v in r["lines"]["families"].items()}, "p": r["p"], "reading": r["verdict"],
            "per_origin": [{k: v for k, v in x.items() if k != "selected"} for x in r["per_origin"]]}


# ============================================================================ OVL-BOOKX-ROBFILT
def rf_read(R: C.RobFilt, rng, reps: int = REPS_RF) -> dict:
    Bk = R.book_matrix(reps, rng)
    D, nd, s0 = C.family_D(Bk, list(R.NAMES), reps)
    del Bk
    bS, bE = R.books()
    nd["boot_centred"] = C.boot_pair(bS, bE, REPS, rng) - D
    L = C.lines(nd)
    return {"D": D, "sr_filtered": C.sr(bS), "sr_all": C.sr(bE), "lines": L, "p": C.pvals(D, nd), "verdict": C.verdict(D, L),
            "counts": R.counts()}


def rf_periods(R: C.RobFilt) -> dict:
    bS, bE = R.books()
    days = np.concatenate([np.full(len(x["F"]), x["m"].year) for x in R.months])
    out = {}
    for a, b in ((2012, 2016), (2017, 2021), (2022, 2026)):
        m = (days >= a) & (days <= b)
        out[f"{a}-{b}"] = {"sr_filtered": C.sr(bS[m]), "sr_all": C.sr(bE[m]), "D": C.sr(bS[m]) - C.sr(bE[m])}
    return out


def main() -> None:
    t0 = time.time()
    gate()
    rng = np.random.default_rng(C.SEED + 1)
    P = C.Panel()
    res = {"programme": "BKTIER", "seed": C.SEED + 1}
    res["AUD"] = aud(P, rng)
    log("ROBFILT")
    RF = C.RobFilt(P, C.RF_M0, C.RF_M1)
    RH = C.RobFilt(P, C.RF_H0, C.RF_H1)
    res["ROBFILT"] = {"IS": rf_read(RF, rng), "HO": rf_read(RH, rng), "periods": rf_periods(RF)}
    log("ROBFILT", res["ROBFILT"]["IS"]["D"], res["ROBFILT"]["IS"]["verdict"], "HO", res["ROBFILT"]["HO"]["D"], res["ROBFILT"]["HO"]["verdict"])
    res["secs"] = round(time.time() - t0)
    C.save("res.json", res)
    log("done", json.dumps(C.jsonable({"AUD_IS": [res["AUD"]["IS"]["D"], res["AUD"]["IS"]["verdict"]], "AUD_HO": [res["AUD"]["HO"]["D"], res["AUD"]["HO"]["verdict"]],
                                       "RF_IS": [res["ROBFILT"]["IS"]["D"], res["ROBFILT"]["IS"]["verdict"]], "RF_HO": [res["ROBFILT"]["HO"]["D"], res["ROBFILT"]["HO"]["verdict"]]})))


if __name__ == "__main__":
    main()
