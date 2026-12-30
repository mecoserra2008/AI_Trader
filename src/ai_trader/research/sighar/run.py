"""SIGHAR registered statistics (frozen at the premise commit; refuse before the premise passed: RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name sighar --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sighar.run

OSA-HAR1D-BYNEW. On the by1h coins with no bn1h file (data.by_new_coins), 00:00 UTC origins with a HAR print (har_unavailable
dropped and counted): H = har_var (tools.market_state's printed HAR-1d variance, short fits included), A = the corrected house
1.33 x 24 sigma_1h^2; target RV24; stats.seg_eval: z_d = QL_H - 0.99 QL_A day means, NW lag 7; pass iff zbar + M_PASS SE < 0;
contradicts iff dbar - M_CONTRA SE_d > 0 (QL_H - QL_A), with the premise-calibrated multipliers per segment (common.M_PASS /
M_CONTRA; the nominal 1.96 verdicts are reported beside them). llm_in_sample = segment IS (origins before 2026-07-01; by1h starts 2024-12-01, so in
effect 2025-01 .. 2026-06); clean_holdout = HO (2026-07-01 .. by1h's end, 2026-12-18). The rebuilt design must equal the
premise's design.parquet. Arms (same rule, own labels, no verdict weight): Garman-Klass HAR (har_gk) vs A; the squared day
return r24^2 as the target; the overlap control (by1h coins in DESKXR's primary Binance set); short-fit origins only; default
(180-day) fits only; coins listed < 365 days / >= 365 days at the origin; universe L (overlap); HAR vs the uncorrected house.
Descriptive: c* = mean(RV24 / F) per segment for the uncorrected house and for HAR.

OSA-SIGFAC-AGE. H = 1.50 x 24 sigma_1h^2 for coins listed < 365 days at the origin, else 1.33 x 24 sigma_1h^2; A = 1.33 x 24
sigma_1h^2; same rule. llm_in_sample: bn1h E2 2023-24H1 and E3 2024H2-26H1 (premise's bn_panel.parquet, SIGNAT's frozen
design; supports iff both pass, contradicts iff either contradicts); clean_holdout: by1h-new HO (all origins, not only HAR
rows). Arms: bn1h E1 and HO; by1h-new IS; the overlap control.

Holm over the programme's two tested ids per segment; Sidak at origin's ledger N (FORECAST, PROGRAM).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.sighar import common as C
from ai_trader.research.sighar import data as D
from ai_trader.research.sighar import stats as S


def fc(df: pl.DataFrame) -> dict[str, np.ndarray]:
    s1 = df["sigma_1h"].to_numpy()
    age = df["age_days"].fill_null(1e9).to_numpy()
    g = lambda c: df[c].fill_null(np.nan).to_numpy().astype(float)  # noqa: E731
    return {"house_c": C.FACTOR * 24.0 * s1**2, "house_u": 24.0 * s1**2, "har": g("har_var"), "har180": g("har180"), "har60": g("har60"),
            "har_gk": g("har_gk"), "house_age": np.where(age < C.AGE_DAYS, C.FACTOR_YOUNG, C.FACTOR) * 24.0 * s1**2}


def cell(x: pl.DataFrame, h: str, a: str, target: str = "rv24", hid: str = "OSA-HAR1D-BYNEW", seg: str = "IS") -> dict:
    """seg_eval with the registered multipliers of (hid, seg) (common.M_PASS / M_CONTRA)."""
    F = fc(x)
    y = x["rv24"].to_numpy() if target == "rv24" else x["r24"].to_numpy() ** 2
    return S.seg_eval(x["ts"].to_numpy(), y, F[h], F[a], m_pass=C.M_PASS[hid][seg], m_contra=C.M_CONTRA[hid][seg]) | {"coins": x["symbol"].n_unique()}


def segs(df: pl.DataFrame, h: str, a: str, mask=None, target: str = "rv24") -> dict:
    out = {}
    for k in C.SEGS_BY:
        x = df.filter(pl.col("seg") == k)
        if mask is not None:
            x = x.filter(mask)
        out[k] = cell(x, h, a, target, seg=k)
    return out


def holm(ps: dict) -> dict:
    ks = sorted(ps, key=lambda k: ps[k])
    m, run, out = len(ks), 0.0, {}
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def main() -> dict:
    from ai_trader.research.modelrisk.common import UNIVERSE_L

    pr = C.gate()
    new, ov, _ = D.by_new_coins()
    des = pl.read_parquet(C.OUT / "design.parquet")
    parts = []
    for grp, coins in (("new", new), ("overlap", ov)):
        df, qa = D.panel_by(coins, keep_outcome=True)
        # deviation after registration (disclosed in the results commit and report): the frozen line read all(q.get("rv_equal", True)),
        # which treats coins with no origins (rv_equal None: the check does not apply) as failures; only an explicit False fails now
        if any(q.get("rv_equal") is False for q in qa):
            raise SystemExit("RB-1: RV24 differs from signat.data.next24 on some coin")
        parts.append(df.with_columns(pl.lit(grp).alias("grp")))
    df = pl.concat(parts)
    a = df.select("grp", "symbol", "ts", "sigma_1h", "har_var").sort(["grp", "symbol", "ts"])
    b = des.select("grp", "symbol", "ts", "sigma_1h", "har_var").sort(["grp", "symbol", "ts"])
    if not (a.height == b.height and a.select("grp", "symbol", "ts").equals(b.select("grp", "symbol", "ts"))
            and np.array_equal(a["sigma_1h"].to_numpy(), b["sigma_1h"].to_numpy())
            and np.array_equal(a["har_var"].fill_null(-1.0).to_numpy(), b["har_var"].fill_null(-1.0).to_numpy())):
        raise SystemExit("RB-1: the run's design differs from the premise's design.parquet")
    df = df.join(des.select("grp", "symbol", "ts", "age_days"), on=["grp", "symbol", "ts"], how="left")
    res: dict = {"design_equal": True}
    nw = df.filter(pl.col("grp") == "new")
    hv = pl.col("har_var").is_not_null()
    res["har_unavailable_dropped"] = {sg: int(nw.filter((pl.col("seg") == sg) & ~hv).height) for sg in C.SEGS_BY}
    P = segs(nw, "har", "house_c", mask=hv)
    res["primary"] = P
    res["verdict"] = {"llm_in_sample": S.seg_verdict(P["IS"]), "clean_holdout": S.seg_verdict(P["HO"]), "p_IS": P["IS"]["p_sup"], "p_HO": P["HO"]["p_sup"]}
    C.log("primary", res["verdict"], {k: (round(P[k]["rel"], 4), P[k]["pass"], P[k]["contra"]) for k in P})
    ovl = df.filter(pl.col("grp") == "overlap")
    arms = {"gk_har_vs_house_c": segs(nw, "har_gk", "house_c", mask=hv & pl.col("har_gk").is_not_null()),
            "target_r24sq": segs(nw, "har", "house_c", mask=hv, target="r24"),
            "overlap_control": segs(ovl, "har", "house_c", mask=hv),
            "short_fit_only": segs(nw, "har", "house_c", mask=hv & pl.col("short_fit")),
            "default_fit_only": segs(nw, "har180", "house_c", mask=pl.col("har180").is_not_null()),
            "young_lt365": segs(nw, "har", "house_c", mask=hv & (pl.col("age_days") < C.AGE_DAYS)),
            "old_ge365": segs(nw, "har", "house_c", mask=hv & (pl.col("age_days") >= C.AGE_DAYS)),
            "universe_L_overlap": segs(ovl, "har", "house_c", mask=hv & pl.col("symbol").is_in(list(UNIVERSE_L))),
            "har_vs_house_u": segs(nw, "har", "house_u", mask=hv)}
    res["arms"] = {k: {"cells": v, "verdict": {"IS": S.seg_verdict(v["IS"]), "HO": S.seg_verdict(v["HO"])}} for k, v in arms.items()}
    des_c = {}
    for sg in C.SEGS_BY:
        x = nw.filter((pl.col("seg") == sg) & hv & (pl.col("rv24") > 0))
        F = fc(x)
        rv = x["rv24"].to_numpy()
        des_c[sg] = {"cstar_house_u": float(np.mean(rv / F["house_u"])), "cstar_har": float(np.mean(rv / F["har"])),
                     "median_ln_rv_over_har": float(np.median(np.log(rv / F["har"]))), "n": x.height}
    res["descriptive"] = des_c
    # OSA-SIGFAC-AGE
    bn = pl.read_parquet(C.OUT / "bn_panel.parquet")
    if C.sha_file(C.OUT / "bn_panel.parquet") != pr["pins"]["bn_panel_parquet"]:
        raise SystemExit("RB-1: bn_panel.parquet changed since the premise")
    bn = bn.with_columns(pl.lit(None, dtype=pl.Float64).alias("har180"), pl.lit(None, dtype=pl.Float64).alias("har60"), pl.lit(None, dtype=pl.Float64).alias("har_gk"))
    ag = lambda x, sg: cell(x, "house_age", "house_c", hid="OSA-SIGFAC-AGE", seg=sg)  # noqa: E731
    AG = {"E2": ag(bn.filter(pl.col("era") == "E2"), "IS"), "E3": ag(bn.filter(pl.col("era") == "E3"), "IS"), "HO": ag(nw.filter(pl.col("seg") == "HO"), "HO")}
    isv = ("supports" if AG["E2"]["pass"] and AG["E3"]["pass"] else "contradicts" if AG["E2"]["contra"] or AG["E3"]["contra"] else "inconclusive")
    res["age"] = {"cells": AG, "verdict": {"llm_in_sample": isv, "clean_holdout": S.seg_verdict(AG["HO"]),
                                           "p_IS": max(AG["E2"]["p_sup"], AG["E3"]["p_sup"]), "p_HO": AG["HO"]["p_sup"]},
                  "young_share": {"E2": float((bn.filter(pl.col("era") == "E2")["age_days"] < C.AGE_DAYS).mean()),
                                  "E3": float((bn.filter(pl.col("era") == "E3")["age_days"] < C.AGE_DAYS).mean()),
                                  "HO": float((nw.filter(pl.col("seg") == "HO")["age_days"] < C.AGE_DAYS).mean())},
                  "arms": {"bn_E1": ag(bn.filter(pl.col("era") == "E1"), "IS"), "bn_HO": ag(bn.filter(pl.col("era") == "HO"), "HO"),
                           "by_new_IS": ag(nw.filter(pl.col("seg") == "IS"), "IS"), "overlap_IS": ag(ovl.filter(pl.col("seg") == "IS"), "IS"),
                           "overlap_HO": ag(ovl.filter(pl.col("seg") == "HO"), "HO")}}
    C.log("age", res["age"]["verdict"], {k: (round(v.get("rel", float("nan")), 4), v["pass"], v["contra"]) for k, v in AG.items()})
    nF, nP = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    mult = {"ledger_family": C.ledger_family("DESKAUD"), "n_FORECAST": nF, "n_PROGRAM": nP}
    for seg, key in (("IS", "p_IS"), ("HO", "p_HO")):
        ps = {"OSA-HAR1D-BYNEW": res["verdict"][key], "OSA-SIGFAC-AGE": res["age"]["verdict"][key]}
        mult[seg] = {"raw": ps, "holm": holm(ps), "sidak_FORECAST": {k: C.sidak(v, nF) for k, v in ps.items()}, "sidak_PROGRAM": {k: C.sidak(v, nP) for k, v in ps.items()}}
    res["multiplicity"] = mult
    res["qa"] = {"coins_new": len(new), "coins_overlap": len(ov), "origins": df.height}
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({"verdict": r["verdict"], "age": r["age"]["verdict"]}))
    sys.exit(0)
