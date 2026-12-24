"""Book v1 backtest table from the stored BOOKX streams (declared weights, no parameter search) + the frozen spec file.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --name bookv1 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookv1.backtest
        -> data/research/bookv1/backtest.json, data/research/bookv1/frozen_spec.json, data/research/bookv1/book_daily.parquet

Every number here is IN-SAMPLE with respect to the selection: the components were chosen after seeing the BOOKX / TRENDSR /
WS16 / XTA / TRB / CARRY results including the 2026-H2 holdout (disclosed in H-BOOKV1-F). Sizing is ex ante (lagged).
The variants and statistics were fixed in the diary (2026-12-24 11:00 UTC) before this ran.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.bookv1 import spec as SP
from ai_trader.research.bookx import book as B
from ai_trader.research.bookx import streams as ST

OUT = ST.R / "bookv1"
IS0, CUT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
VARIANTS = ("v1", "v1P", "v1_xta", "v1_nocap", "v1_nocarry", "v1_wfgate",            # registered v1 (H-BOOKV1-F) + sensitivities
            "v1b", "v1bP", "v1b_xta", "v1b_nocap", "v1b_wfgate")                       # addendum b (H-BOOKV1-Fb, post hoc)
CODE_FILES = (
    "src/ai_trader/research/bookv1/spec.py", "src/ai_trader/research/bookv1/backtest.py", "src/ai_trader/research/bookv1/forward.py",
    "src/ai_trader/research/bookx/forward.py", "src/ai_trader/research/bookx/book.py", "src/ai_trader/research/bookx/streams.py",
    "src/ai_trader/research/compare_build.py", "src/ai_trader/research/trend_spec.py", "src/ai_trader/research/stress.py",
    "src/ai_trader/research/port_study.py", "src/ai_trader/agent/trend_sleeves.py", "src/ai_trader/research/xta.py",
    "src/ai_trader/research/trb_run.py", "src/ai_trader/research/trb_core.py", "src/ai_trader/research/trb_data.py",
    "src/ai_trader/research/trendsr/engine.py", "src/ai_trader/research/trendsr/run.py", "src/ai_trader/research/trendsr/data.py",
    "src/ai_trader/research/trendsr/forward.py", "src/ai_trader/research/carry/forward.py", "src/ai_trader/research/carry/sim.py",
    "src/ai_trader/research/carry/models.py", "src/ai_trader/research/carry/data.py", "src/ai_trader/risk/shadow_inputs.py",
)
DATA_FILES = ("data/research/bookx/streams.parquet", "data/research/bookx/manifest.json", "data/research/bookx/forward/producible.json",
              "data/research/bookx/forward/frozen_book.json", "data/models/carry/carry_f_v1.json")


def sha(path) -> str:
    h = hashlib.sha256()
    with open(ST.ROOT / path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_v() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    W, meta = ST.load()
    sids = sorted(set(SP.WS16) | set(SP.XTA) | {SP.TRB, SP.FUT, SP.CARRY})
    W, meta = W[sids].loc[:END], meta.loc[sids]
    V = B.vol_scale(W, B.kind_of(meta))
    return W, V, meta


def wf_active(W: pd.DataFrame, meta: pd.DataFrame, cl: dict) -> pd.DataFrame:
    """Walk-forward gate: stream active in calendar year Y iff BOOKX past_stats before Jan 1 Y: eligible, mean > 0, p < 0.15."""
    sids = SP.all_streams(cl)
    D = B.Data(W[sids], meta.loc[sids])
    act = pd.DataFrame(False, index=W.index, columns=sids)
    sel = {}
    for y in range(IS0.year, END.year + 1):
        tau = pd.Timestamp(f"{y}-01-01")
        s = D.past_stats(tau)
        ok = s["eligible"] & (s["mean"] > 0) & (s["p"] < 0.15)
        on = list(s.index[ok])
        sel[str(y)] = on
        act.loc[tau:pd.Timestamp(f"{y}-12-31"), on] = True
    return act, sel


def stats(r: pd.Series) -> dict:
    s = B.book_stats(r)
    return {k: s.get(k) for k in ("start", "end", "days", "sharpe", "nw_t", "p_one", "cagr", "vol", "max_dd", "worst_month", "calmar")}


def per_year(r: pd.Series) -> dict:
    out = {}
    for y, g in r.groupby(r.index.year):
        if len(g) < 30:
            continue
        out[str(y)] = {"ret": float(np.prod(1 + g.to_numpy()) - 1), "sharpe": B.sharpe(g.to_numpy()), "max_dd": SP.max_dd(g)}
    return out


def var_shares(bk: pd.DataFrame, cl: dict, seg: slice) -> dict:
    x = bk.loc[seg]
    v = x["book"].var()
    return {k: float(x[f"contrib_{k}"].cov(x["book"]) / v) if v > 0 else None for k in cl}


def run() -> dict:
    W, V, meta = load_v()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "label": "IN-SAMPLE (selection with hindsight; HO used in the selection)",
           "segments": {"IS": [str(IS0.date()), str((CUT - pd.Timedelta(days=1)).date())], "HO": [str(CUT.date()), str(END.date())]},
           "variants": {}}
    books = {}
    for var in VARIANTS:
        cl = SP.clusters(SP.base_variant(var))
        cap = None if var.endswith("_nocap") else SP.CRYPTO_CAP
        act, sel = (wf_active(W, meta, cl) if var.endswith("_wfgate") else (None, None))
        bk = SP.compose(V, cl, crypto_cap=cap, active=act, notional=SP.notional_of(var), raw=W)
        books[var] = bk
        r = bk["book"]
        is_, ho = r.loc[IS0:CUT - pd.Timedelta(days=1)], r.loc[CUT:END]
        ent = {"IS": stats(is_), "HO": stats(ho), "per_year": per_year(r.loc[IS0:END]),
               "var_share_IS": var_shares(bk, cl, slice(IS0, CUT - pd.Timedelta(days=1))),
               "mean_exposure_IS": {k: float(bk.loc[IS0:CUT, f"e_{k}"].mean()) for k in cl},
               "M_mean_IS": float(bk.loc[IS0:CUT, "M"].mean()),
               "exposure_turnover_per_day_IS": float(sum((bk[f"e_{k}"] * bk[f"L_{k}"]).diff().abs().loc[IS0:CUT].mean() for k in cl)),
               "dd_p95_182d_IS": SP.dd_p95(is_), "cluster_contrib_ret_by_year": {
                   k: {str(y): float(g.sum()) for y, g in bk[f"contrib_{k}"].loc[IS0:END].groupby(bk.loc[IS0:END].index.year)} for k in cl}}
        if SP.CRYPTO in cl:
            ent["cap_binding_share_IS"] = float((bk.loc[IS0:CUT, "M"] / len(cl) > SP.CRYPTO_CAP).mean())
        ent["worst_days_IS"] = {str(d.date()): float(v) for d, v in is_.nsmallest(5).items()}
        if sel is not None:
            ent["wf_selection"] = sel
        res["variants"][var] = ent
        print(var, json.dumps({"IS": ent["IS"]["sharpe"], "HO": ent["HO"]["sharpe"], "dd_p95": ent["dd_p95_182d_IS"]}, default=float), flush=True)
    # per-stream and per-cluster stats (vol-scaled streams; cluster = L_k c_k of the v1 book)
    v1 = books["v1"]
    comp = {}
    for s in sorted(set(SP.all_streams(SP.clusters("v1"))) | set(SP.XTA)):
        x = V[s]
        comp[s] = {"first": str(W[s].first_valid_index().date()), "IS": stats(x.loc[IS0:CUT - pd.Timedelta(days=1)].dropna()),
                   "HO": stats(x.loc[CUT:END].dropna()), "per_year_sharpe": {k: v["sharpe"] for k, v in per_year(x.loc[IS0:END].dropna()).items()}}
    for k in SP.clusters("v1"):
        x = v1[f"L_{k}"] * v1[f"c_{k}"]
        comp[f"cluster|{k}"] = {"IS": stats(x.loc[IS0:CUT - pd.Timedelta(days=1)]), "HO": stats(x.loc[CUT:END]),
                                "per_year_sharpe": {k2: v["sharpe"] for k2, v in per_year(x.loc[IS0:END]).items()}}
    v1b = books["v1b"]
    comp["cluster|CARRY_notional_v1b"] = {"IS": stats(v1b["contrib_CARRY"].loc[IS0:CUT - pd.Timedelta(days=1)]),
                                          "HO": stats(v1b["contrib_CARRY"].loc[CUT:END])}
    res["components"] = comp
    cols = SP.all_streams(SP.clusters("v1"))
    D = V.loc[IS0:END, cols].fillna(0.0)
    Cl = pd.DataFrame({k: v1[f"L_{k}"] * v1[f"c_{k}"] for k in SP.clusters("v1")}).loc[IS0:END]
    res["corr"] = {"streams_daily": D.corr().round(3).to_dict(), "streams_weekly": D.resample("W-SUN").sum().corr().round(3).to_dict(),
                   "clusters_daily": Cl.corr().round(3).to_dict(), "clusters_weekly": Cl.resample("W-SUN").sum().corr().round(3).to_dict(),
                   "ws16_vs_xta_daily": {c: float(V.loc[IS0:END, f"WS16|spec_a|{c}"].corr(V.loc[IS0:END, f"XTA|C|{c}"])) for c in SP.COINS}}
    wk = Cl.resample("W-SUN").sum()
    worst = wk.sum(axis=1) <= wk.sum(axis=1).quantile(0.10)
    res["corr"]["clusters_weekly_worst_decile"] = wk[worst].corr().round(3).to_dict()
    res["bookx_wf_reference"] = {"note": "BOOKX H-BOOKX-1b primary walk-forward (ERF|R15|A|ALL, universe U'), research/reports/bookx_2026-12-22.md",
                                 "IS_sharpe": 0.40, "IS_t": 0.78, "HO_sharpe": 0.38, "max_dd": -0.29}
    OUT.mkdir(parents=True, exist_ok=True)
    keep = ["book", "M"] + [c for c in v1.columns if c.startswith(("contrib_", "e_", "L_"))]
    pd.concat({v: books[v]["book"] for v in VARIANTS}, axis=1).to_parquet(OUT / "book_daily_variants.parquet")
    v1[keep].to_parquet(OUT / "book_daily.parquet")
    v1b[keep].to_parquet(OUT / "book_daily_v1b.parquet")
    Cb = pd.DataFrame({k: v1b[f"contrib_{k}"] for k in SP.clusters("v1")}).loc[IS0:END]
    res["corr"]["clusters_v1b_contrib_daily"] = Cb.corr().round(3).to_dict()
    res["corr"]["clusters_v1b_contrib_weekly"] = Cb.resample("W-SUN").sum().corr().round(3).to_dict()
    (OUT / "backtest.json").write_text(json.dumps(B._js(res), indent=1, default=float), encoding="utf-8")
    freeze(res)
    return res


def freeze(res: dict) -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ST.ROOT, check=False).stdout.strip()
    fz = {"version": "bookv1.v1", "hypothesis": "H-BOOKV1-F", "registered_commit": "fa78461", "git_head_at_freeze": head,
          "ts": datetime.now(UTC).isoformat(timespec="seconds"), "forward_start": "2026-12-24", "read_day": "2027-06-23",
          "clusters_spec": SP.clusters("v1"), "clusters_forward": SP.clusters("v1P"), "crypto_cap": SP.CRYPTO_CAP,
          "lev_cap": SP.LEV_CAP, "win": SP.WIN, "min_obs": SP.MIN_OBS, "tgt_daily": SP.TGT,
          "dd_p95_182d_IS_v1P": res["variants"]["v1P"]["dd_p95_182d_IS"], "dd_p95_182d_IS_v1": res["variants"]["v1"]["dd_p95_182d_IS"],
          "dd_p95_182d_IS_v1bP": res["variants"]["v1bP"]["dd_p95_182d_IS"], "dd_p95_182d_IS_v1b": res["variants"]["v1b"]["dd_p95_182d_IS"],
          "addendum_b": {"hypothesis": "H-BOOKV1-Fb", "registered_commit": "421053d", "notional_clusters": list(SP.NOTIONAL_B)},
          "kill": {"K1_first_n": 100, "K1_mean_R": -0.30, "K2_dd_mult": 2.0, "K3_days": 3},
          "code_sha256": {p: sha(p) for p in CODE_FILES if (ST.ROOT / p).exists()},
          "data_sha256": {p: sha(p) for p in DATA_FILES if (ST.ROOT / p).exists()}}
    (OUT / "frozen_spec.json").write_text(json.dumps(fz, indent=1, default=float), encoding="utf-8")
    return fz


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "freeze":
        freeze(json.loads((OUT / "backtest.json").read_text(encoding="utf-8")))
    else:
        run()
