"""HFFX P2 (strategy tests, gated by P1) and the cross-timeframe test.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_p2 f2      -> data/research/hffx/p2/f2.json   (H-HFFX-4)
    ... h12                                                                    -> data/research/hffx/p2/h12.json  (H-HFFX-12)

Generic 'std' evaluation (operational reading logged in the diary before any P1/P2 statistic): per cell a daily R matrix
[days x variants]; expanding 5-block purged walk-forward selection -> WF-OOS day-clustered one-sided p, Holm across the
family's cells; final variant = best IS Sharpe; holdout mean R same sign with t >= 1; DSR (N = all variants x cells of the
family); PBO from CPCV (10 groups, k = 2); baselines compared on the final variant's IS mean R per trade.
F2 specifics: one observation per session window (zero-fill windows included): R = sum of level-trade net / alpha (one grid
step = one risk unit), R_sig = sum net / sigma_L-hat; baselines = the two registered placebos (random same-day window, the
DST-naive fixed clock) by a day-bootstrap of the paired mean difference (p < 0.05); F2 has no regime gate, so the ungated /
VOLTF baselines are not applicable.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from ai_trader.research import hffx_data as HD
from ai_trader.research import hffx_eval as E
from ai_trader.research import hffx_study as S

P2 = HD.OUT / "p2"
SESS_NAME = {v["code"]: k for k, v in S.SESSIONS.items()}


def _days(lo: int, hi: int) -> np.ndarray:
    return np.arange(lo, hi + 1, dtype=np.int64)


def std_cells(obs: pl.DataFrame, n_family: int, insample_only: set[str], baseline_check=None) -> dict:
    """obs: one row per trade / observation with columns cell, var, R, gR, cR, R_sig, day, seg, net, gross, cost, fund.
    baseline_check(cell, var, ins_obs) -> dict of {name: {"beats": bool, ...}}."""
    cells = {}
    var_srs = []
    mats = {}
    for cell, g in obs.group_by("cell"):
        cell = cell[0] if isinstance(cell, tuple) else cell
        ins = g.filter(pl.col("seg") == 0)
        if ins.height < 30:
            continue
        days = _days(int(ins["day"].min()), int(ins["day"].max()))
        vs = sorted(ins["var"].unique().to_list())
        M = np.column_stack([E.daily(ins.filter(pl.col("var") == v), days) for v in vs])
        mats[cell] = (g, ins, days, vs, M)
        for j in range(M.shape[1]):
            s = M[:, j].std(ddof=1)
            if s > 0:
                var_srs.append(M[:, j].mean() / s)
    var_sr = float(np.var(var_srs, ddof=1)) if len(var_srs) > 1 else 0.0
    for cell, (g, ins, days, vs, M) in mats.items():
        sel, picks = E.walk_forward(M)
        ok = sel >= 0
        dsel = {int(days[i]): vs[sel[i]] for i in np.flatnonzero(ok)}
        wf = ins.filter(pl.col("day").is_in(list(dsel))).with_columns(pl.col("day").replace_strict(dsel, default=-1).alias("_v"))
        wf = wf.filter(pl.col("var") == pl.col("_v"))
        tm = E.trade_mean(wf)
        j = E.pick(M, np.arange(M.shape[0]))
        vstar = vs[j]
        fin_is = ins.filter(pl.col("var") == vstar)
        ho = g.filter((pl.col("seg") == 1) & (pl.col("var") == vstar))
        ho_days = _days(int(ho["day"].min()), int(ho["day"].max())) if ho.height else np.zeros(0, np.int64)
        c = {"variants": vs, "wf": {**tm, "picks": [vs[p] for p in picks], "sharpe": E.sharpe(M[ok, sel[ok]]) if ok.any() else float("nan")},
             "final_var": vstar, "is": E.summary(fin_is, days), "ho": E.summary(ho, ho_days) if ho.height else None,
             "dsr": E.dsr(M[:, j], n_family, var_sr), "cpcv": E.cpcv_pbo(M), "insample_only": cell.split("|")[0] in insample_only}
        fin15 = E.with_r(fin_is.select([x for x in fin_is.columns if x not in ("net", "R", "gR", "cR", "R_sig", "day", "seg")]), 1.5) \
            if "fund" in fin_is.columns and "risk" in fin_is.columns else None
        if fin15 is not None:
            c["is_cost15"] = E.summary(fin15, days)
        if baseline_check is not None:
            c["baselines"] = baseline_check(cell, vstar, ins)
        cells[cell] = c
    ks = list(cells)
    ph = E.holm([cells[k]["wf"]["p"] for k in ks])
    for k, p in zip(ks, ph, strict=True):
        cells[k]["wf"]["p_holm"] = float(p)
    for k, c in cells.items():
        b_ok = all(v.get("beats", False) for v in c.get("baselines", {}).values()) if c.get("baselines") else True
        is_pass = (c["wf"]["p_holm"] < 0.05 and c["wf"]["mean"] > 0 and (c["dsr"] or 0) >= 0.95 and c["cpcv"]["pbo"] < 0.5 and b_ok)
        ho_pass = bool(is_pass and not c["insample_only"] and c["ho"] and np.isfinite(c["ho"]["t_trade"]) and c["ho"]["R_mean"] > 0
                       and c["ho"]["t_trade"] >= 1)
        c["is_pass"], c["ho_pass"], c["baselines_ok"] = bool(is_pass), ho_pass, b_ok
    return cells


def verdicts(cells: dict, pooled_is: dict, pooled_ho: dict | None) -> tuple[str, str]:
    n_is = sum(c["is_pass"] for c in cells.values())
    n_ho = sum(c["ho_pass"] for c in cells.values())
    is_v = "supports" if n_is >= 1 else "contradicts" if (pooled_is["mean"] < 0 and pooled_is["t"] < -1.645) else "inconclusive"
    if n_ho >= 1:
        ho_v = "supports"
    elif pooled_ho and np.isfinite(pooled_ho.get("t", np.nan)) and pooled_ho["mean"] < 0 and pooled_ho["t"] < -1.645:
        ho_v = "contradicts"
    else:
        ho_v = "inconclusive"
    return is_v, ho_v


# ------------------------------------------------------------------ F2


def f2_obs() -> pl.DataFrame:
    stem = S.RUNS / "B_f2"
    man = json.loads(stem.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    lmap = {}
    for it in man["items"]:
        nm = it["name"].split("|")[0]
        for sp in it["sess"]:
            for li, L in enumerate(sp["L"]):
                lmap[(it["id"], sp["code"], li)] = (nm, L, it["tf"])
    t = S.load_trades(stem).filter(pl.col("job") == 4)
    t = t.with_columns((pl.col("var") // 1000).alias("code"), ((pl.col("var") // 100) % 10).alias("li"), (pl.col("var") % 100).alias("nc"))
    mk = t.filter(pl.col("reason") == 9).select("item", "code", "li", "nc", "win", "sig_ts", "entry_ts", pl.col("risk").alias("alpha"),
                                                 pl.col("sig").alias("sig_L"))
    tr = t.filter(pl.col("reason") != 9).group_by("item", "code", "li", "nc", "win", "sig_ts").agg(
        pl.len().alias("fills"), pl.col("gross").sum(), pl.col("cost").sum(), pl.col("fund").sum(),
        (pl.col("reason") == 1).sum().alias("tps"))
    o = mk.join(tr, on=["item", "code", "li", "nc", "win", "sig_ts"], how="left").fill_null(0)
    keys = o.select("item", "code", "li").unique()
    names = {(r["item"], r["code"], r["li"]): lmap[(r["item"], r["code"], r["li"])] for r in keys.iter_rows(named=True)}
    o = o.with_columns(pl.struct("item", "code", "li").map_elements(lambda s: "|".join([names[(s["item"], s["code"], s["li"])][0], SESS_NAME[s["code"]],
                                                                                          str(names[(s["item"], s["code"], s["li"])][1])]),
                                                                    return_dtype=pl.Utf8).alias("cell"))
    o = o.with_columns(pl.col("nc").alias("var"), pl.col("alpha").alias("risk"), pl.col("sig_L").alias("sig"))
    return E.with_r(o.with_columns(pl.col("sig_ts").alias("entry_ts")))


def _boot_paired(d: np.ndarray, B: int = 2000, seed: int = 3) -> float:
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return float("nan")
    rng = np.random.default_rng(seed)
    m = d.mean()
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return float(np.mean(bs - m >= m))


def f2() -> dict:
    o = f2_obs()
    real = o.filter(pl.col("win") == 0)
    plac = {1: o.filter(pl.col("win") == 1), 2: o.filter(pl.col("win") == 2)}

    def base(cell, v, ins):
        out = {}
        r = ins.filter(pl.col("var") == v).select("sig_ts", pl.col("R").alias("r"))
        for w, nm in ((1, "placebo_random_window"), (2, "placebo_fixed_clock")):
            p = plac[w].filter((pl.col("cell") == cell) & (pl.col("var") == v) & (pl.col("seg") == 0)).select("sig_ts", pl.col("R").alias("p"))
            j = r.join(p, on="sig_ts", how="inner")
            if j.height < 20:
                out[nm] = {"beats": None, "n": j.height, "note": "n/a"}
                continue
            d = (j["r"] - j["p"]).to_numpy()
            pv = _boot_paired(d)
            out[nm] = {"beats": bool(d.mean() > 0 and pv < 0.05), "n": j.height, "diff_R": float(d.mean()), "p": pv,
                       "placebo_R": float(j["p"].mean())}
        # n/a placebos (e.g. fixed clock = the real open all year) do not block
        return {k: (v if v["beats"] is not None else {**v, "beats": True}) for k, v in out.items()}

    n_cells = real["cell"].n_unique()
    cells = std_cells(real, n_cells * 6, S.INSAMPLE_ONLY_F2, base)
    pooled_is = E.trade_mean(real.filter(pl.col("seg") == 0))
    pooled_ho = E.trade_mean(real.filter(pl.col("seg") == 1)) if real.filter(pl.col("seg") == 1).height else None
    is_v, ho_v = verdicts(cells, pooled_is, pooled_ho)
    ins = real.filter(pl.col("seg") == 0)
    agg = {"sessions": ins.height, "fills_per_session": float(ins["fills"].mean()), "gross_R": float(ins["gR"].mean()), "cost_R": float(ins["cR"].mean()),
           "net_R": float(ins["R"].mean()), "gross_bp": float(ins["gross"].mean() * 1e4), "cost_bp": float(ins["cost"].mean() * 1e4),
           "net_bp": float(ins["net"].mean() * 1e4)}
    # bar-vs-tick fill check is reported from the DCXT tick minutes where available (see report)
    out = {"cells": cells, "n_cells": len(cells), "n_is_pass": sum(c["is_pass"] for c in cells.values()),
           "n_ho_pass": sum(c["ho_pass"] for c in cells.values()), "pooled_is": pooled_is, "pooled_ho": pooled_ho, "agg_is": agg,
           "verdict_is": is_v, "verdict_ho": ho_v}
    P2.mkdir(parents=True, exist_ok=True)
    (P2 / "f2.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1, default=float))
    for k, c in sorted(cells.items(), key=lambda kv: -kv[1]["wf"]["mean"] if np.isfinite(kv[1]["wf"]["mean"]) else 0)[:12]:
        print(k, f"WF R {c['wf']['mean']:+.3f} t {c['wf']['t']:+.2f} pH {c['wf']['p_holm']:.2f} | IS v{c['final_var']} R {c['is']['R_mean']:+.3f} "
                 f"SR {c['is']['sharpe']:+.2f} DSR {c['dsr']:.2f} PBO {c['cpcv']['pbo']:.2f} | HO "
                 + (f"R {c['ho']['R_mean']:+.3f} t {c['ho']['t_trade']:+.2f}" if c["ho"] else "-"))
    return out


# ------------------------------------------------------------------ H-HFFX-12


def h12() -> dict:
    out = {}
    fams = {}
    f2p = P2 / "f2.json"
    if f2p.exists():
        o = f2_obs().filter((pl.col("win") == 0) & (pl.col("seg") == 0))
        o = o.with_columns(pl.col("cell").str.split("|").list.get(2).alias("scale"))
        fams["F2 (window length L)"] = o
    f4p = P2 / "f4_trades.parquet"
    if f4p.exists():
        t = pl.read_parquet(f4p).filter((pl.col("seg") == 0) & (pl.col("book") == "chain"))
        fams["F4 (period P)"] = t.with_columns(pl.col("tf").alias("scale"))
    for name, d in fams.items():
        per = {}
        for sc, g in d.group_by("scale"):
            tm = E.trade_mean(g, "R_sig")
            per[sc[0] if isinstance(sc, tuple) else sc] = tm
        ks = sorted(per)
        q = E.cochran_q(np.array([per[k]["mean"] for k in ks]), np.array([per[k]["se"] for k in ks]))
        v = "supports" if (q["p"] > 0.10 and q["I2"] < 0.25) else "contradicts" if q["p"] < 0.01 else "inconclusive"
        out[name] = {"per_scale": per, "q": q, "verdict": v}
        print(name, json.dumps({k: (round(per[k]["mean"], 4), round(per[k]["se"], 4), per[k]["n"]) for k in ks}), json.dumps(q), v)
    P2.mkdir(parents=True, exist_ok=True)
    (P2 / "h12.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["f2", "h12"])
    a = ap.parse_args()
    {"f2": f2, "h12": h12}[a.cmd]()


if __name__ == "__main__":
    main()
