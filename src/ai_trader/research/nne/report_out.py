"""Plot-ready small files of NNE generation 1 (data/research/nne/out/), from the fold sums (in-sample stage A) and the
sealed confirm files (only those that exist).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.nne.report_out

gen1_grid.csv            every finished job: hypothesis, arch, config, CV mean QS (pooled and per horizon), relative
                         difference vs NNX-Q and LinQ (%), NW t, IUT p (rows of the same row set)
imp_curve.csv            IMP schedules: round, sparsity, CV QS, relative to the dense round (%)
cell_residuals.csv       per model and v0 cell: share of total QS, mean QS, excess over the model's mean, diff vs NNX-Q
monthly_vs_nnxq.csv      per chosen model and month: relative QS difference vs NNX-Q (%)
continual.json           H-5 forgetting matrices and block QS
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ai_trader.research.nne import gen1 as G


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def grid() -> list[dict]:
    rows = []
    for j, sp in G.JOBS.items():
        if G.folds_done(j) < G.K:
            continue
        S, _ = G.load_job(j)
        v = S[sp.get("main_variant", "q")]
        which = sp.get("pool", "p")
        r = {"job": j, "hyp": sp.get("hyp", ""), "kind": sp["kind"], "rowset": sp["rowset"], "arch": sp["arch"],
             "config": json.dumps(sp["config"]), "qs": G.mean_qs(v, which), "qs_1h": G.mean_qs(v, "0"),
             "qs_4h": G.mean_qs(v, "1"), "qs_24h": G.mean_qs(v, "2")}
        refs = G.REFS.get(sp["rowset"])
        if refs and all(G.folds_done(x) == G.K for x in refs.values()):
            for nm, rj in refs.items():
                R = G.load_job(rj)[0]["q"]
                pr = G.paired(v, R, which)
                r[f"rel_vs_{nm}_pct"], r[f"t_vs_{nm}"], r[f"p_lt_vs_{nm}"] = pr["rel_pct"], pr["t"], pr["p_lt"]
        rows.append(r)
    return rows


def imp_curve() -> list[dict]:
    rows = []
    for j in [x for x in G.JOBS if x.startswith("imp_")]:
        if G.folds_done(j) < G.K:
            continue
        S, metas = G.load_job(j)
        sp = metas[0]["sparsity"]
        q0 = G.mean_qs(S["r0"])
        for r in range(6):
            q = G.mean_qs(S[f"r{r}"])
            rows.append({"job": j, "round": r, "sparsity": sp[r], "qs": q, "rel_vs_dense_pct": 100 * (q / q0 - 1)})
        if "reinit5" in S:
            q = G.mean_qs(S["reinit5"])
            rows.append({"job": j, "round": "reinit5", "sparsity": sp[5], "qs": q, "rel_vs_dense_pct": 100 * (q / q0 - 1)})
    return rows


def cell_residuals(jobs: list[str]) -> list[dict]:
    rows = []
    Rn = G.load_job("ref_nnxq")[0]["q"]
    for j in jobs:
        if G.folds_done(j) < G.K:
            continue
        sp = G.JOBS[j]
        S = G.load_job(j)[0][sp.get("main_variant", "q")]
        cell = S["key"] % 10
        tot = S["sp"].sum()
        mall = tot / S["np"].sum()
        for c in range(1, 10):
            m = cell == c
            q = S["sp"][m].sum() / S["np"][m].sum()
            r = {"job": j, "cell": f"R{c}", "share": float(S["sp"][m].sum() / tot), "qs": float(q), "excess": float(q - mall)}
            if sp["rowset"] == "main" and j != "ref_nnxq":
                d = G.paired(S, Rn, cells=[c])
                r["rel_vs_nnxq_pct"], r["t_vs_nnxq"] = d["rel_pct"], d["t"]
            rows.append(r)
    return rows


def monthly(jobs: list[str]) -> list[dict]:
    rows = []
    Rn = G.load_job("ref_nnxq")[0]["q"]
    dn, mn = G.daily(Rn)
    for j in jobs:
        if G.folds_done(j) < G.K or G.JOBS[j]["rowset"] != "main":
            continue
        S = G.load_job(j)[0][G.JOBS[j].get("main_variant", "q")]
        dc, mc = G.daily(S)
        common, ia, ib = np.intersect1d(dc, dn, return_indices=True)
        mon = common.astype("datetime64[D]").astype("datetime64[M]")
        for mo in np.unique(mon):
            k = mon == mo
            rows.append({"job": j, "month": str(mo), "rel_vs_nnxq_pct": float(100 * (mc[ia][k].mean() / mn[ib][k].mean() - 1)),
                         "days": int(k.sum())})
    return rows


def main(chosen: list[str] | None = None) -> None:
    out = G.out_dir()
    g = grid()
    _write_csv(out / "gen1_grid.csv", g)
    _write_csv(out / "imp_curve.csv", imp_curve())
    chosen = chosen or ["ref_nnxq", "ref_linq"] + [r["job"] for r in g if r["kind"] == "trial"]
    _write_csv(out / "cell_residuals.csv", cell_residuals(chosen))
    _write_csv(out / "monthly_vs_nnxq.csv", monthly([c for c in chosen if c != "ref_nnxq"]))
    p = G.ck_dir("cont") / "R.json"
    if p.is_file():
        (out / "continual.json").write_text(p.read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
