"""D-XSTS-DECOMP: V11's TS P&L proxy split into class-mean (all-market + between-class) and within-class components per period.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc27.xsts

RB-1 first (frozen code, stored numbers): V11SIG panel sha16; XSFUT b IS / P3 (xsfut.premise.setup + xsfut.common.fe_b); FUTHZ
b13 / b26 / b52 P3 (futhz.common on its official-46 weekly panel); ROBTIME R and within-class R_w (robtime.common on the futtail
weekly market sleeve). Then the registered decomposition (block DESC27). Output: data/research/desc27/xsts.json.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import common as C

CELLS = ("PRE", "IS", "P1", "P2", "P3", "HO")
RB1 = {"panel_sha16": "bbba91f754cd5876",
       "xsfut_b": {"IS": 0.020513884889322462, "P3": 0.041652835160986744},
       "futhz_b_P3": {13: -0.04634482879395091, 26: -0.07172508615122014, 52: -0.04928839017947851},
       "robtime_R": -0.18884095698511918, "robtime_Rw": -0.06645474946139274}
TOL = 1e-9


def summarise(dec: dict, rows: np.ndarray, scale: float = 1.0) -> dict:
    """Per-market weekly means x 52 of each component over the cell's weeks, shares of total and NW t."""
    n = dec["n"]
    ok = rows & (n > 0)
    out = {"weeks": int(ok.sum())}
    for k in ("total", "cm", "allm", "between", "within"):
        x = dec[k][ok] / n[ok] * scale
        out[k] = {"ann": float(x.mean() * 52), "nw_t": C.nw_t(x, 13)}
    tot = out["total"]["ann"]
    for k in ("cm", "allm", "between", "within"):
        out[k]["share_of_total"] = float(out[k]["ann"] / tot) if tot != 0 else float("nan")
    return out


def per_class(dec: dict, rows: np.ndarray, scale: float = 1.0) -> dict:
    n = dec["n"]
    ok = rows & (n > 0)
    return {c: {"cm_ann": float((v["cm"][ok] / n[ok] * scale).mean() * 52), "wc_ann": float((v["wc"][ok] / n[ok] * scale).mean() * 52),
                "mean_live": float(v["n"][ok].mean())} for c, v in dec["per_cls"].items()}


def rb1(pre, M, SIG) -> dict:
    from ai_trader.research.futhz import common as FH
    from ai_trader.research.robtime import common as RC
    from ai_trader.research.robtime import premise as RP
    from ai_trader.research.v11sig import common as VS
    from ai_trader.research.xsfut import common as XC

    out = {}
    sha = C.BS.sha_file(VS.OUT / "panel.npz")[:16]
    out["panel_sha16"] = {"got": sha, "want": RB1["panel_sha16"], "ok": sha == RB1["panel_sha16"]}
    # XSFUT (premise.setup's body with the already-built base)
    P = XC.panel(pre)
    grp = P["cls"]
    X = XC.ranks(P["L121"], P["live"], grp)
    bx = {c: XC.fe_b(X, P["Y"], P["cells"][c], grp) for c in ("IS", "P3")}
    out["xsfut_b"] = {c: {"got": bx[c], "want": RB1["xsfut_b"][c], "ok": abs(bx[c] - RB1["xsfut_b"][c]) < TOL} for c in bx}
    del P, X
    # FUTHZ (run.tsm's point estimates)
    FP = FH.weekly_panel(pre)
    Y = FH.target(FP["Z"])
    td = FH.target_dates(FP["dates"])
    rows = FH.in_cell(td, "P3")
    bf = {L: FH.fe_b(FH.regressor(FP["Z"], L, "sign"), Y, rows) for L in (13, 26, 52)}
    out["futhz_b_P3"] = {str(L): {"got": bf[L], "want": RB1["futhz_b_P3"][L], "ok": abs(bf[L] - RB1["futhz_b_P3"][L]) < TOL} for L in bf}
    # ROBTIME (run.trait's primary and within-class point estimates)
    W0 = pd.read_parquet(RC.SLEEVE)
    names46 = list(W0.columns)
    kk = [pre.names.index(n) for n in names46]
    cls = np.array([pre.cls[k] for k in kk])
    mondays = pd.DatetimeIndex(W0.index)
    uni = RC.universe(pre, M, SIG)
    Lv = RC.weekly_live(pre.dates, uni[:, kk], names46, mondays)
    D = RP.designs(mondays)
    S3 = RC.block_sharpes(W0.to_numpy(float), Lv.to_numpy(bool), D["B3"][0], RC.MIN_LIVE3)
    R = float(np.nanmean(RC.rhos(S3)))
    Rw = float(RC.stat(RC.demean_class(S3, cls)))
    out["robtime"] = {"R": {"got": R, "want": RB1["robtime_R"], "ok": abs(R - RB1["robtime_R"]) < TOL},
                      "Rw": {"got": Rw, "want": RB1["robtime_Rw"], "ok": abs(Rw - RB1["robtime_Rw"]) < TOL}}
    out["all_ok"] = bool(out["panel_sha16"]["ok"] and all(v["ok"] for v in out["xsfut_b"].values())
                         and all(v["ok"] for v in out["futhz_b_P3"].values()) and out["robtime"]["R"]["ok"] and out["robtime"]["Rw"]["ok"])
    return out, FP


def run() -> dict:
    t0 = time.time()
    from ai_trader.research.futhz import common as FH
    from ai_trader.research.v11sig import common as VS
    from ai_trader.research.xsfut import common as XC

    pre, M, SIG = XC.base()
    res = {"version": C.VERSION, "id": "D-XSTS-DECOMP"}
    res["rb1"], FP = rb1(pre, M, SIG)
    C.log("[xsts] rb1", res["rb1"]["all_ok"], f"{time.time() - t0:.0f}s")
    V = VS.load_panel()
    cls = np.asarray(V["cls"]).astype(str)
    cells = VS.week_cells(V["d"], V["e"])
    S, Z = V["S"], V["Z"]
    res["panel"] = {"weeks": int(len(V["d"])), "markets": int(S.shape[1]), "classes": sorted(set(cls.tolist())),
                    "live_market_weeks": int((np.isfinite(S) & np.isfinite(Z)).sum())}
    main = C.decompose(S / 10.0, Z, cls)
    clip = C.decompose(S / 10.0, np.clip(Z, -XC.ZCAP, XC.ZCAP), cls)
    res["primary"] = {c: summarise(main, cells[c]) for c in CELLS}
    res["clip_arm"] = {c: summarise(clip, cells[c]) for c in CELLS}
    res["p3_minus_p1"] = {k: res["primary"]["P3"][k]["ann"] - res["primary"]["P1"][k]["ann"] for k in ("total", "cm", "allm", "between", "within")}
    res["p3_minus_p2"] = {k: res["primary"]["P3"][k]["ann"] - res["primary"]["P2"][k]["ann"] for k in ("total", "cm", "allm", "between", "within")}
    res["per_class"] = {c: per_class(main, cells[c]) for c in ("IS", "P1", "P2", "P3")}
    res["identity_max_abs"] = float(np.nanmax(np.abs(main["total"] - main["cm"] - main["within"])))
    # FUTHZ arm: sum X Y of the sign regressors, with slope-equivalents beside FUTHZ's pooled (FE) b
    Y = FH.target(FP["Z"])
    td = FH.target_dates(FP["dates"])
    fcls = np.asarray(FP["cls"]).astype(str)
    arm = {}
    for L in (13, 26, 52):
        X = FH.regressor(FP["Z"], L, "sign")
        dec = C.decompose(X, Y, fcls)
        m = np.isfinite(X) & np.isfinite(Y)
        xx = np.where(m, X * X, 0.0).sum(1)
        arm[str(L)] = {}
        for c in CELLS:
            rows = FH.in_cell(td, c)
            den = float(xx[rows].sum())
            arm[str(L)][c] = {"weeks": int(rows.sum()), "fe_b": FH.fe_b(X, Y, rows),
                              **{k: float(dec[k][rows].sum() / den) if den > 0 else float("nan") for k in ("total", "cm", "allm", "between", "within")},
                              "per_class_within": {cc: float(v["wc"][rows].sum() / den) for cc, v in dec["per_cls"].items()},
                              "per_class_cm": {cc: float(v["cm"][rows].sum() / den) for cc, v in dec["per_cls"].items()}}
    res["futhz_arm"] = arm
    res["secs"] = time.time() - t0
    C.save("xsts.json", res)
    C.log("[xsts]", {c: (round(res["primary"][c]["total"]["ann"], 3), round(res["primary"][c]["cm"]["ann"], 3), round(res["primary"][c]["within"]["ann"], 3)) for c in CELLS},
          f"{res['secs']:.0f}s")
    return res


if __name__ == "__main__":
    run()
