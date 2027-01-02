"""D-BKTIER-P and D-BKTIER-DESIGN (IDEATION-26 section 7 rows 1-2): RB-1 reproductions, counts, null families and
their lines, planted-world calibration and IP-1 power. No observed statistic of AUD-BOOKTIER-WF or OVL-BOOKX-ROBFILT is
computed here: the selected books are scored only in planted worlds (forward means replaced), and the lines come from
random / permuted selections and from bootstraps of random same-size pairs.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bktier.premise
"""

from __future__ import annotations

import json
import subprocess
import time

import numpy as np
import pandas as pd

from ai_trader.research.bookx import book as B
from ai_trader.research.bookx import streams as ST

from . import common as C

REPS = 2000
PLANT = 1000
FAMS = ["COTX", "XTA", "TRENDSR", "OPTX", "WS16", "XSEQ", "CARRY", "RELX", "TRB", "FUNDX", "PORT", "RVX", "XSEW", "VOLTF", "VOLX", "WKMMR"]
SPEC_FAMS = {"COTX": 78, "XTA": 77, "TRENDSR": 68, "OPTX": 26, "WS16": 25, "XSEQ": 14, "CARRY": 8, "RELX": 8, "TRB": 4, "FUNDX": 3,
             "PORT": 3, "RVX": 3, "XSEW": 3, "VOLTF": 1, "VOLX": 1, "WKMMR": 1}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rb1() -> dict:
    out = {}
    out["streams_sha"] = C.sha_file(ST.OUT / "streams.parquet")[:16]
    out["xvb_sha"] = C.sha_file(ST.OUT / "streams_xvb.parquet")[:16]
    out["sha_ok"] = out["streams_sha"] == C.STREAMS_SHA and out["xvb_sha"] == C.XVB_SHA
    # (a) BOOKX's 3a screen re-run by its frozen code (its save() captured, nothing written to bookx/res)
    stored = json.loads((B.OUT / "screen.json").read_text(encoding="utf-8"))
    cap = {}
    old = B.save
    B.save = lambda name, obj: cap.__setitem__(name, B._js(obj))
    try:
        D = B.Data(extra=True)
        B.screen(D)
    finally:
        B.save = old
    new = cap["screen"]
    keys = ("is_sharpe", "is_t", "is_p")
    dmax, cell_mis = 0.0, []
    for sid, c in stored["cells"].items():
        n = new["cells"][sid]
        for k in keys:
            if c[k] is not None and n[k] is not None:
                dmax = max(dmax, abs(float(c[k]) - float(n[k])))
            elif (c[k] is None) != (n[k] is None):
                cell_mis.append((sid, k))
        if c["cell"] != n["cell"]:
            cell_mis.append((sid, "cell"))
    fam_eq = all(stored["families"][h][k] == new["families"][h][k] for h in stored["families"] for k in ("n", "k_is_pass", "ho_same_sign"))
    out["screen"] = {"n_cells": len(stored["cells"]), "max_abs_diff": dmax, "mismatches": cell_mis[:20], "families_equal": fam_eq,
                     "ok": dmax <= 1e-6 and not cell_mis and fam_eq}
    # (b) the 65-stream frozen book (select R15 ALL at 2026-12-23 on U', ERF weights) from frozen functions
    fz = json.loads((ST.OUT / "forward" / "frozen_book.json").read_text(encoding="utf-8"))
    Dub = B.Data(drop=B.DROP["Ub"])
    tau = B.END + pd.Timedelta(days=1)
    sel = B.select(Dub, tau, "R15", "ALL")
    w = B.weights(Dub, sel, "ERF", tau)
    dw = max(abs(float(w.get(s, 0.0)) - float(v)) for s, v in fz["weights"].items())
    out["frozen_book"] = {"n": len(sel), "n_stored": fz["n"], "same_set": set(sel) == set(fz["weights"]), "max_abs_weight_diff": dw,
                          "ok": len(sel) == fz["n"] == 65 and set(sel) == set(fz["weights"]) and dw <= 1e-6}
    # (c) bktier's own screen_at with BOOKX's split reproduces screen.json's cells (the replay code is BOOKX's rule)
    Pu = C.Panel(drop=(), extra=True)
    scr = C.screen_at(Pu, C.CUT, C.END + pd.Timedelta(days=1))
    mis, d2 = [], 0.0
    for sid, c in stored["cells"].items():
        r = scr.loc[sid]
        if r["cell15"] != c["cell"]:
            mis.append(sid)
        for k, kk in (("is_sharpe", "is_sr"), ("is_t", "is_t"), ("is_p", "is_p")):
            if c[k] is not None and np.isfinite(r[kk]):
                d2 = max(d2, abs(float(c[k]) - float(r[kk])))
    out["replay_code"] = {"cell_mismatches": mis[:20], "n_mismatch": len(mis), "max_abs_diff": d2, "ok": not mis and d2 <= 1e-6}
    return out


def counts(P: C.Panel, Pfull: C.Panel) -> dict:
    fam = pd.Series(Pfull.fam).value_counts().to_dict()
    alive = {str(y): int(sum(1 for f in Pfull.first if pd.notna(f) and f <= pd.Timestamp(f"{y}-01-01"))) for y in (2012, 2016, 2019, 2021, 2023)}
    q = pd.Series([f for f in Pfull.first]).quantile([0, 0.25, 0.5, 0.75, 1.0])
    return {"n_streams": len(Pfull.sids), "n_primary": len(P.sids), "families": fam, "families_match_spec": fam == SPEC_FAMS,
            "alive_before_jan1": alive, "first_date_quantiles": [str(pd.Timestamp(x).date()) for x in q],
            "span": [str(Pfull.idx[0].date()), str(Pfull.idx[-1].date())]}


def origin_counts(origs: dict) -> dict:
    out = {}
    for name, o in origs.items():
        scr = o.scr
        e = scr[scr["eligible"]]
        row = {"T": o.T, "window": [o.a, o.b], "days": len(o.F), "eligible": len(e)}
        for rule in ("R15s", "R15io", "R05s"):
            s = C.select(scr, rule)
            row[rule] = len(s)
            row[f"{rule}_by_family"] = pd.Series([C.prefix(x) for x in s]).value_counts().to_dict() if s else {}
        row["eligible_by_family"] = e["fam"].value_counts().to_dict()
        row["cells_eligible"] = e["cell15"].value_counts().to_dict()
        out[name] = row
    return out


def design_dates(P: C.Panel, origs: dict) -> dict:
    """D-BKTIER-DESIGN: first registry commit of each family's hypotheses (git log -S on origin's registry history)."""
    out = {}
    for f in FAMS:
        r = subprocess.run(["git", "log", "origin/main", "--reverse", "-S", f"H-{f}-", "--format=%h %aI", "--", "research/hypotheses.yaml"],
                           cwd=C.ROOT, capture_output=True, text=True)
        line = (r.stdout.strip().splitlines() or [""])[0]
        h, d = (line.split(" ", 1) + [""])[:2] if line else ("", "")
        dd = pd.Timestamp(d[:10]) if d else pd.NaT
        j = np.where(P.fam == f)[0]
        starts = [P.first[i] for i in j]
        row = {"commit": h, "date": str(dd.date()) if pd.notna(dd) else None, "n_streams": len(j),
               "stream_start_min": str(min(starts).date()) if starts else None, "stream_start_median": str(pd.Series(starts).median().date()) if starts else None}
        share = {}
        for name, o in origs.items():
            h0 = o.T - pd.DateOffset(months=C.PHO_M)
            is_span = (P.idx[0], h0 - pd.Timedelta(days=1))
            fw = (o.a, o.b)

            def frac(a, b):
                if pd.isna(dd):
                    return None
                tot = (b - a).days + 1
                pre = (min(b, dd - pd.Timedelta(days=1)) - a).days + 1
                return max(0.0, min(1.0, pre / tot)) if tot > 0 else None
            share[name] = {"IS_before_design": frac(*is_span), "fwd_before_design": frac(*fw)}
        row["share_before_design"] = share
        out[f] = row
    return out


def boot_expected(origs: list[C.Origin], rng, n_pairs: int = 20, reps: int = 400) -> dict:
    """Expected size of the centred block-bootstrap line from random same-size pairs (no selected book is scored)."""
    lo, hi = [], []
    for _ in range(n_pairs):
        draws = np.zeros(reps)
        for o in origs:
            if o.k == 0:
                continue
            ix = rng.choice(len(o.E), o.k, replace=False)
            bS, bE = o.F[:, ix].mean(1), o.F.mean(1)
            draws += (C.boot_pair(bS, bE, reps, rng) - (C.sr(bS) - C.sr(bE))) / len(origs)
        lo.append(np.quantile(draws, 0.05))
        hi.append(np.quantile(draws, 0.95))
    return {"q05_mean": float(np.mean(lo)), "q95_mean": float(np.mean(hi)), "q95_max": float(np.max(hi)), "n_pairs": n_pairs, "reps": reps}


def family_lines(origs: list[C.Origin], mats: list[dict]) -> dict:
    """Real-data lines of the selection families for the mean over origins (the selected book is not scored)."""
    acc = None
    for o, M in zip(origs, mats):
        n = len(o.E)
        names = list(M)
        W = np.hstack([np.full((n, 1), 1.0 / n)] + [M[f] for f in names])
        s = C.sharpe_cols(o.F @ W)
        reps = M[names[0]].shape[1]
        nd = {f: s[1 + i * reps:1 + (i + 1) * reps] - s[0] for i, f in enumerate(names)}
        acc = {f: v / len(origs) for f, v in nd.items()} if acc is None else {f: acc[f] + v / len(origs) for f, v in nd.items()}
    return C.lines(acc)


def vol_diag(o: C.Origin) -> dict:
    """Forward realised vol of the ex-ante-scaled streams (1 = as forecast) and the E book's variance share of its top 5."""
    sd = o.F.std(0, ddof=1)
    bE = o.F.mean(1)
    n = o.F.shape[1]
    contrib = np.array([np.cov(o.F[:, j], bE)[0, 1] / n for j in range(n)]) / bE.var(ddof=1)
    top = np.sort(contrib)[::-1]
    return {"fwd_vol_q": [float(np.quantile(sd, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)], "fwd_vol_max": float(sd.max()),
            "E_var_share_top5": float(top[:5].sum()), "E_var_share_top1": float(top[0]),
            "top1": o.E[int(np.argmax(contrib))]}


def aud_block(name: str, origs: list[C.Origin], rng, res: dict, reps_lines: int, reps_w: int, draws: int) -> dict:
    mats = C.pick_mats(origs, reps_lines, rng)
    L = family_lines(origs, mats)
    be = boot_expected(origs, rng)
    hi, lo = max(L["hi"], be["q95_mean"]), min(L["lo"], be["q05_mean"])
    mw = C.pick_mats(origs, reps_w, rng)
    cal = {"k0": C.world_calib(origs, mw, 0.0, draws, rng, be["q95_mean"], be["q05_mean"]),
           "k05": C.world_calib(origs, mw, 0.5, draws, rng, be["q95_mean"], be["q05_mean"]),
           "k1": C.world_calib(origs, mw, 1.0, draws, rng, be["q95_mean"], be["q05_mean"]),
           "common_drift": C.world_calib(origs, mw, None, draws, rng, be["q95_mean"], be["q05_mean"], common=True)}
    return {"lines_real": L | {"boot_expected": be, "hi_with_boot": hi, "lo_with_boot": lo}, "calibration": cal,
            "size": cal["k0"]["supports_rate"], "size_common_drift": cal["common_drift"]["supports_rate"],
            "power_k05_raw": cal["k05"]["supports_rate"], "power_k05_x05": C.HAIRCUT * cal["k05"]["supports_rate"],
            "power_k1_raw": cal["k1"]["supports_rate"]}


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(C.SEED)
    res = {"programme": "BKTIER", "as_of_data": str(C.END.date()), "seed": C.SEED}
    log("rb1")
    res["rb1"] = rb1()
    log("rb1", json.dumps({k: v.get("ok") if isinstance(v, dict) else v for k, v in res["rb1"].items()}))
    Pfull = C.Panel(drop=())
    P = C.Panel()
    res["counts"] = counts(P, Pfull)
    log("origins")
    origs = {str(T.date()): C.Origin(P, T) for T in C.ORIGINS_IS + [C.ORIGIN_HO]}
    res["origins"] = origin_counts(origs)
    IS = [origs[str(T.date())] for T in C.ORIGINS_IS]
    HO = [origs[str(C.ORIGIN_HO.date())]]
    # XVB arm feasibility (U'' panel): eligible XVB streams at any origin
    Px = C.Panel(drop=C.DROP, extra=True)
    xv = {}
    for T in C.ORIGINS_IS + [C.ORIGIN_HO]:
        s = C.screen_at(Px, T - pd.DateOffset(months=C.PHO_M), T)
        xv[str(T.date())] = int((s["eligible"] & (s["fam"] == "XVB")).sum())
    res["xvb_eligible"] = xv
    del Px
    log("design")
    res["design"] = design_dates(P, origs)
    log("AUD lines and in-world calibration")
    for o in IS + HO:
        res["origins"][str(o.T.date())]["vol_diag"] = vol_diag(o)
    res["aud"] = {"IS": aud_block("IS", IS, rng, res, REPS, 300, 400), "HO": aud_block("HO", HO, rng, res, REPS, 300, 400)}
    log("AUD", json.dumps(C.jsonable({s: {k: v for k, v in res["aud"][s].items() if k.startswith(("size", "power"))} for s in ("IS", "HO")})))
    # IP-1 later read: the 2027-01-01 origin on the producible (forward-marked) streams; power proxied by the 2025-07-01
    # origin restricted to those streams (365 days)
    prod = json.loads((ST.OUT / "forward" / "producible.json").read_text(encoding="utf-8"))["streams"]
    plist = [s for s, v in prod.items() if v.get("producible") and s in P.sids]
    Pp = C.Panel(W=P.W[plist], drop=())
    op = C.Origin(Pp, pd.Timestamp("2025-07-01"))
    res["later_proxy"] = {"universe": len(plist), "eligible": len(op.E), "selected": op.k}
    if op.k:
        res["later_proxy"] |= aud_block("LATER", [op], rng, res, 1000, 300, 400)
    if op.k:
        mw = C.pick_mats([op], 300, rng)
        be = res["later_proxy"]["lines_real"]["boot_expected"]
        res["later_proxy"]["q975"] = {w: C.world_calib([op], mw, kk, 400, rng, be["q95_mean"], be["q05_mean"], q=0.975)
                                      for w, kk in (("k0", 0.0), ("k05", 0.5), ("k1", 1.0))}
    log("later proxy", json.dumps(C.jsonable({k: v for k, v in res["later_proxy"].items() if not isinstance(v, dict)})))
    # ---------------------------------------------------------------- OVL-BOOKX-ROBFILT
    log("robfilt build")
    RF = C.RobFilt(P, C.RF_M0, C.RF_M1)
    RH = C.RobFilt(P, C.RF_H0, C.RF_H1)
    res["rf_counts"] = {"IS": RF.counts(), "HO": RH.counts()}
    log("robfilt", json.dumps(C.jsonable(res["rf_counts"])))

    def rf_boot_expected(R: C.RobFilt, n_pairs=20, reps=400):
        lo, hi = [], []
        _, bE = R.books()
        for _ in range(n_pairs):
            parts = []
            for x in R.months:
                n, k, F = len(x["E"]), len(x["S"]), x["F"]
                parts.append(F[:, rng.choice(n, k, replace=False)].mean(1) if k and n else np.zeros(len(F)))
            bS = np.concatenate(parts)
            d = C.boot_pair(bS, bE, reps, rng) - (C.sr(bS) - C.sr(bE))
            lo.append(np.quantile(d, 0.05))
            hi.append(np.quantile(d, 0.95))
        return {"q05_mean": float(np.mean(lo)), "q95_mean": float(np.mean(hi)), "n_pairs": n_pairs, "reps": reps}

    def rf_block(R: C.RobFilt) -> dict:
        Bk = R.book_matrix(500, rng)
        s = C.sharpe_cols(Bk[:, 1:])                       # column 0 (the filtered book) is not scored here
        nd = {f: s[1 + i * 500:1 + (i + 1) * 500] - s[0] for i, f in enumerate(R.NAMES)}
        del Bk
        L = C.lines(nd)
        be = rf_boot_expected(R)
        cal = {"k0": R.world_calib(P, 200, 0.0, 300, rng, be["q95_mean"], be["q05_mean"]),
               "k05": R.world_calib(P, 200, 0.5, 300, rng, be["q95_mean"], be["q05_mean"]),
               "k02": R.world_calib(P, 200, 0.2, 300, rng, be["q95_mean"], be["q05_mean"])}
        return {"lines_real": L | {"boot_expected": be, "hi_with_boot": max(L["hi"], be["q95_mean"]), "lo_with_boot": min(L["lo"], be["q05_mean"])},
                "calibration": cal, "size": cal["k0"]["supports_rate"], "power_k05_raw": cal["k05"]["supports_rate"],
                "power_k05_x05": C.HAIRCUT * cal["k05"]["supports_rate"], "power_k02_raw": cal["k02"]["supports_rate"]}
    res["rf"] = {"IS": rf_block(RF), "HO": rf_block(RH)}
    log("RF", json.dumps(C.jsonable({s: {k: v for k, v in res["rf"][s].items() if k.startswith(("size", "power"))} for s in ("IS", "HO")})))
    # ---------------------------------------------------------------- family labels and the later read's feed
    from ai_trader.research import ledger as LG
    res["family_labels"] = {"DESKAUD": LG.family_of("DESKAUD"), "BOOKX-1": LG.family_of("BOOKX-1"), "BOOKX-C": LG.family_of("BOOKX-C")}
    prod = json.loads((ST.OUT / "forward" / "producible.json").read_text(encoding="utf-8"))["streams"]
    res["later_feed"] = {"producible_streams": sum(1 for v in prod.values() if v.get("producible")), "frozen_streams": len(prod),
                         "note": "bookx.forward marks only the 46 producible frozen-book streams; no producer extends the other 276"}
    checks = {"sha": res["rb1"]["sha_ok"], "screen": res["rb1"]["screen"]["ok"], "frozen_book": res["rb1"]["frozen_book"]["ok"],
              "replay_code": res["rb1"]["replay_code"]["ok"], "n_streams_323": res["counts"]["n_streams"] == 323,
              "families_match": res["counts"]["families_match_spec"], "origins_eligible_ge_100": all(v["eligible"] >= 100 for v in res["origins"].values()),
              "selected_ge_3": all(v["R15s"] >= 3 for v in res["origins"].values()), "aud_size_ok": max(res["aud"][s]["size"] for s in ("IS", "HO")) <= 0.05, "rf_size_ok": max(res["rf"][s]["size"] for s in ("IS", "HO")) <= 0.05,
              "labels": res["family_labels"]["DESKAUD"] == "FORECAST"}
    res["checks"] = checks
    res["all_pass"] = all(checks.values())
    res["secs"] = round(time.time() - t0)
    C.save("premise.json", res)
    log("done", json.dumps(checks), "all_pass", res["all_pass"], f"{res['secs']}s")


if __name__ == "__main__":
    main()
