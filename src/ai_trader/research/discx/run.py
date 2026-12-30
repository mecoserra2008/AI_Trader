"""DISCX run (block rules as registered; RB-1 gate on premise.json).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name discx --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.discx.run disc|nvda|mon|all

REP-TFDISC-ES: pooled 'weekday' rows (IVV on ES_F, QQQ on NQ_F; ext raw 1d gaps; futures QA; ex-dividend days out) per
segment Y1 (2024-08 .. 2025-06), Y2 (2025-07 .. 2026-06), HO (2026-07 .. 12-21) by stats.disc_seg (calibrated design-null
rule with the premise's rho_day). llm_in_sample row = Y1 and Y2 (supports iff both support, contradicts iff either
contradicts); clean_holdout row = HO. Reported arms (no verdict weight): IVV and QQQ separately; the ETF 1h source (09:30 bar
open); the open-to-10:30 bar (the 09:30 bar's close against the previous close); ex-dividend days kept; Monday, post-
holiday and all kinds; rows whose overnight window misses Globex hours (halts / holiday schedules); the futures against the
perp on TFALLOW's QQQ rows (the same days, 2026-05-08 .. 12-21).

MEC-NQDISC-NVDA: NVDA (ext 1h) on NQ_F 'weekday' rows with b_hat; per segment stats.gres_seg. llm_in_sample = Y1 and Y2;
clean_holdout = HO. Arms: the four largest |g_res| nights per segment dropped; TQQQ (control); NVDA's raw gap G (no futures);
an in-segment (hindsight) OLS beta instead of b_hat; Monday rows.

MEC-TFDISC-MON-ES: pooled Monday rows against the same segment's 'weekday' rows by stats.mon_seg (calibrated design-null rule).
llm_in_sample = Y1 and Y2; clean_holdout = HO (17 Mondays: below the 30-Monday minimum, inconclusive as registered). Arms: per
ETF; Monday slope and residual G (unit slope) against Tuesday-Friday; post-holiday rows.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST


def _slim(r: dict) -> dict:
    keep = ("n_rows", "n_days", "first", "last", "b", "a", "r2", "verdict", "pct_rule", "b5_boot", "b95_boot", "r2_lb95_boot", "r2_ub95_boot", "p_decisive", "cal", "why")
    out = {k: r.get(k) for k in keep if k in r}
    if "residual" in r:
        out["residual"] = {k: r["residual"][k] for k in ("G_etf", "G_res", "G_fit", "res_share", "G_res_90", "median_abs_g_minus_f_bp") if k in r["residual"]}
    return out


def _disc(P: pl.DataFrame, rho: float, seed: int, y: str = "g", full: bool = True, min_days: int = C.MIN_DAYS) -> dict:
    if not P.height:
        return {"n_rows": 0, "verdict": "inconclusive"}
    r = ST.disc_seg(P["f"].to_numpy(), P[y].to_numpy(), P["oc"].to_numpy(), P["ds"].to_list(), rho, seed=seed, min_days=min_days,
                    n_cal=C.N_CAL if full else 1000)
    return r if full else _slim(r)


def disc() -> dict:
    pr = C.gate()
    rho = pr["rho_day"]
    out: dict = {"segments": {}, "arms": {}, "rho_day": rho}
    U = DA.pooled(("weekday",))
    for i, (s, (lo, hi)) in enumerate(C.SEGS.items()):
        out["segments"][s] = _disc(DA.seg_rows(U, lo, hi), rho, C.SEED + 10 + i)
        r = out["segments"][s]
        C.log("disc", s, r.get("n_days"), r.get("b"), r.get("r2"), r["verdict"], r.get("pct_rule"))
    v1, v2, vh = (out["segments"][s]["verdict"] for s in ("Y1", "Y2", "HO"))
    ps = [out["segments"][s].get("p_decisive") for s in C.IS_SEGS]
    out["llm_in_sample"] = {"verdict": ST.two_year(v1, v2), "decisive_p": max(ps) if all(p is not None for p in ps) else None}
    out["clean_holdout"] = {"verdict": vh, "decisive_p": out["segments"]["HO"].get("p_decisive")}
    out["strict_both_support"] = bool(out["llm_in_sample"]["verdict"] == "supports" and vh == "supports")
    A = out["arms"]
    segs = {**C.SEGS, "all": ("2024-08-01", "2026-12-23")}
    for etf, fut in C.PAIRS:
        Pe = DA.pooled(("weekday",), pairs=((etf, fut),))
        A[f"pair_{etf}"] = {s: _disc(DA.seg_rows(Pe, lo, hi), rho, C.SEED + 20, full=False) for s, (lo, hi) in segs.items()}
    Ph = DA.pooled(("weekday",), src="ext1h")
    A["etf_1h_source"] = {s: _disc(DA.seg_rows(Ph, lo, hi), rho, C.SEED + 21, full=False) for s, (lo, hi) in C.SEGS.items()}
    Ph2 = Ph.filter(pl.col("r1030").is_finite())
    A["open_to_1030"] = {s: _disc(DA.seg_rows(Ph2, lo, hi), rho, C.SEED + 22, y="r1030", full=False) for s, (lo, hi) in C.SEGS.items()}
    Px = DA.pooled(("weekday",), exdiv=True)
    A["exdiv_kept"] = {s: _disc(DA.seg_rows(Px, lo, hi), rho, C.SEED + 23, full=False) for s, (lo, hi) in C.SEGS.items()}
    Pm = DA.pooled(("monday",))
    A["monday_rows"] = {s: _disc(DA.seg_rows(Pm, lo, hi), rho, C.SEED + 24, full=False, min_days=15) for s, (lo, hi) in segs.items()}
    Pp = DA.pooled(("post_holiday",))
    A["post_holiday_rows"] = _disc(Pp, rho, C.SEED + 25, full=False, min_days=10)
    Pa = DA.pooled(("weekday", "monday", "post_holiday"))
    A["all_kinds"] = {s: _disc(DA.seg_rows(Pa, lo, hi), rho, C.SEED + 26, full=False) for s, (lo, hi) in C.SEGS.items()}
    Pshort = Pa.filter(pl.col("n_win") < pl.col("n_exp"))
    A["short_window_rows"] = {"rows": Pshort.height, "kinds": dict(Pshort.group_by("kind").len().iter_rows()) if Pshort.height else {},
                              "ols": ST.ols(Pshort["f"].to_numpy(), Pshort["g"].to_numpy()) if Pshort.height > 2 else None,
                              "res_share": float(((Pshort["g"] - Pshort["f"]) ** 2).sum() / (Pshort["g"] ** 2).sum()) if Pshort.height else None}
    # the futures against the perp on TFALLOW's QQQ rows (same days)
    from ai_trader.research.tfallow import common as TAC
    from ai_trader.research.tfallow import data as TAD

    T = TAD.usable(TAD.panel(*TAC.PAIR, "ext1d", "2026-05-01", "2026-12-23")).select("ds", pl.col("x").alias("x_perp"), pl.col("g").alias("g_tfallow"))
    Q = DA.pooled(("weekday",), pairs=(("QQQ", "NQ_F"),))
    J = Q.join(T, on="ds", how="inner")
    if J.height > 2:
        g, f, xp = J["g"].to_numpy(), J["f"].to_numpy(), J["x_perp"].to_numpy()
        A["futures_vs_perp_same_days"] = {"rows": J.height, "first": J["ds"].min(), "last": J["ds"].max(), "g_equal_tfallow": bool(np.allclose(g, J["g_tfallow"].to_numpy(), atol=1e-12)),
                                         "futures": ST.ols(f, g), "perp": ST.ols(xp, g), "res_share_futures": float(((g - f) ** 2).sum() / (g ** 2).sum()),
                                         "res_share_perp": float(((g - xp) ** 2).sum() / (g ** 2).sum()), "corr_f_xperp": float(np.corrcoef(f, xp)[0, 1]),
                                         "G_res_futures": C.CASH_HOURS * float(((g - f) ** 2).sum()) / float((J["oc"].to_numpy() ** 2).sum()),
                                         "G_res_perp": C.CASH_HOURS * float(((g - xp) ** 2).sum()) / float((J["oc"].to_numpy() ** 2).sum())}
    C.save("res_disc.json", out)
    return out


def nvda() -> dict:
    C.gate()
    out: dict = {"segments": {}, "arms": {}}
    R = DA.nvda_rows(*C.NVDA)
    for i, (s, (lo, hi)) in enumerate(C.SEGS.items()):
        S = DA.seg_rows(R, lo, hi)
        r = ST.gres_seg(S["g_res"].to_numpy(), S["oc"].to_numpy(), S["ds"].to_list(), seed=C.SEED + 40 + i)
        r["b_hat_median"] = float(S["b_hat"].median()) if S.height else None
        r["G_etf_raw_gap"] = C.CASH_HOURS * float((S["g"] ** 2).sum()) / float((S["oc"] ** 2).sum()) if S.height else None
        r["res_share"] = float((S["g_res"] ** 2).sum() / (S["g"] ** 2).sum()) if S.height else None
        out["segments"][s] = r
        C.log("nvda", s, r.get("n_days"), r.get("G"), r.get("lb90"), r.get("ub90"), r["verdict"])
    v1, v2, vh = (out["segments"][s]["verdict"] for s in ("Y1", "Y2", "HO"))
    ps = [out["segments"][s].get("p_decisive") for s in C.IS_SEGS]
    out["llm_in_sample"] = {"verdict": ST.two_year(v1, v2), "decisive_p": max(ps) if all(p is not None for p in ps) else None}
    out["clean_holdout"] = {"verdict": vh, "decisive_p": out["segments"]["HO"].get("p_decisive")}
    A = out["arms"]
    drop, ctrl, hind, top = {}, {}, {}, {}
    Rc = DA.nvda_rows(*C.NVDA_CTRL)
    for s, (lo, hi) in C.SEGS.items():
        S = DA.seg_rows(R, lo, hi)
        k = np.argsort(-np.abs(S["g_res"].to_numpy()))[: C.DROP_TOP]
        top[s] = [{"ds": S["ds"][int(i)], "g_res_bp": float(S["g_res"][int(i)] * 1e4), "g_bp": float(S["g"][int(i)] * 1e4), "f_bp": float(S["f"][int(i)] * 1e4)} for i in k]
        Sd = S.with_row_index("ix").filter(~pl.col("ix").is_in([int(i) for i in k]))
        drop[s] = ST.gres_seg(Sd["g_res"].to_numpy(), Sd["oc"].to_numpy(), Sd["ds"].to_list(), seed=C.SEED + 50)
        Sc = DA.seg_rows(Rc, lo, hi)
        ctrl[s] = ST.gres_seg(Sc["g_res"].to_numpy(), Sc["oc"].to_numpy(), Sc["ds"].to_list(), seed=C.SEED + 51) | {
            "b_hat_median": float(Sc["b_hat"].median()) if Sc.height else None,
            "res_share": float((Sc["g_res"] ** 2).sum() / (Sc["g"] ** 2).sum()) if Sc.height else None}
        o = ST.ols(S["f"].to_numpy(), S["g"].to_numpy())
        e = S["g"].to_numpy() - o["a"] - o["b"] * S["f"].to_numpy()
        hind[s] = {"beta_in_segment": o["b"], "r2": o["r2"], "G_res_hindsight": C.CASH_HOURS * float((e ** 2).sum()) / float((S["oc"] ** 2).sum())}
    A["drop_top4"] = drop
    A["top4_nights"] = top
    A["tqqq_control"] = ctrl
    A["hindsight_beta"] = hind
    Rm = DA.nvda_rows(*C.NVDA, kinds=("monday",))
    A["monday_rows"] = {s: ST.gres_seg(DA.seg_rows(Rm, lo, hi)["g_res"].to_numpy(), DA.seg_rows(Rm, lo, hi)["oc"].to_numpy(),
                                       DA.seg_rows(Rm, lo, hi)["ds"].to_list(), seed=C.SEED + 52, min_days=15) for s, (lo, hi) in C.SEGS.items()}
    C.save("res_nvda.json", out)
    return out


def mon() -> dict:
    pr = C.gate()
    rho = pr["rho_day"]
    out: dict = {"segments": {}, "arms": {}}
    M = DA.pooled(("monday",))
    U = DA.pooled(("weekday",))
    for i, (s, (lo, hi)) in enumerate(C.SEGS.items()):
        Sm, St = DA.seg_rows(M, lo, hi), DA.seg_rows(U, lo, hi)
        r = ST.mon_seg(Sm["f"].to_numpy(), Sm["g"].to_numpy(), Sm["week"].to_list(), Sm["ds"].to_list(), St["f"].to_numpy(), St["g"].to_numpy(),
                       St["week"].to_list(), St["ds"].to_list(), rho, seed=C.SEED + 60 + i)
        dmi, ndm = DA.day_index(Sm["ds"].to_list())
        dti, ndt = DA.day_index(St["ds"].to_list())
        r["residual_mon"] = ST.residual(Sm["g"].to_numpy(), Sm["f"].to_numpy(), Sm["oc"].to_numpy(), dmi, len(ndm))
        r["residual_tf"] = ST.residual(St["g"].to_numpy(), St["f"].to_numpy(), St["oc"].to_numpy(), dti, len(ndt))
        out["segments"][s] = r
        C.log("mon", s, r["n_mondays"], r["r2_mon"], r["r2_tf"], r["D"], r["verdict"], r.get("pct_rule"))
    v1, v2, vh = (out["segments"][s]["verdict"] for s in ("Y1", "Y2", "HO"))
    ps = [out["segments"][s].get("p_decisive") for s in C.IS_SEGS]
    out["llm_in_sample"] = {"verdict": ST.two_year(v1, v2), "decisive_p": max(ps) if all(p is not None for p in ps) else None}
    out["clean_holdout"] = {"verdict": vh, "decisive_p": out["segments"]["HO"].get("p_decisive")}
    A = out["arms"]
    for etf, fut in C.PAIRS:
        Me, Ue = DA.pooled(("monday",), pairs=((etf, fut),)), DA.pooled(("weekday",), pairs=((etf, fut),))
        A[f"pair_{etf}"] = {}
        for s, (lo, hi) in C.SEGS.items():
            Sm, St = DA.seg_rows(Me, lo, hi), DA.seg_rows(Ue, lo, hi)
            om, ot = ST.ols(Sm["f"].to_numpy(), Sm["g"].to_numpy()), ST.ols(St["f"].to_numpy(), St["g"].to_numpy())
            A[f"pair_{etf}"][s] = {"mondays": Sm.height, "r2_mon": om["r2"], "r2_tf": ot["r2"], "b_mon": om["b"], "b_tf": ot["b"], "D": om["r2"] - ot["r2"]}
    Pp = DA.pooled(("post_holiday",))
    if Pp.height > 2:
        A["post_holiday"] = {"rows": Pp.height, **ST.ols(Pp["f"].to_numpy(), Pp["g"].to_numpy()),
                             "G_res": C.CASH_HOURS * float(((Pp["g"] - Pp["f"]) ** 2).sum()) / float((Pp["oc"] ** 2).sum()),
                             "G_etf": C.CASH_HOURS * float((Pp["g"] ** 2).sum()) / float((Pp["oc"] ** 2).sum())}
    C.save("res_mon.json", out)
    return out


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "all"
    if a in ("disc", "all"):
        disc()
    if a in ("nvda", "all"):
        nvda()
    if a in ("mon", "all"):
        mon()
