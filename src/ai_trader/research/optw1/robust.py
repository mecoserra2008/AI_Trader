"""OPTW1 post-hoc robustness (written AFTER the registered results; labelled post-hoc in the report, never a verdict change).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.robust   -> data/research/optw1/robust.json

R1  ETH model-price bias: the SVI 7d ATM sits above traded BTC IV by +1.67 / +2.51 / +1.90 / +1.05 / +0.66 / +0.52 vol pts
    (2021..2026, options data audit). ETH has no prints, so assume the same gap for ETH: every E7 short premium is cut by
    q x vega x gap (first order; hedge deltas unchanged) and the O2 family / walk-forward are recomputed.
R2  The O2 walk-forward holdout pick (O2_G_E7_BAND10_MSKIP) and its neighbours at 1.5x costs (rebuilt for E7 entries).
R3  Where the O2 walk-forward P&L comes from: picks by year and the P&L contributed per picked variant.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.optw1 import run as RN
from ai_trader.research.optw1.build import CAP, OUT

GAP = {2021: 1.67, 2022: 2.51, 2023: 1.90, 2024: 1.05, 2025: 0.66, 2026: 0.52}


def haircut(o12: pl.DataFrame, mult: float = 1.0) -> pl.DataFrame:
    e = o12.filter(pl.col("cell") == "E7")
    cut = []
    for r in e.iter_rows(named=True):
        g = GAP.get(r["entry"].year, 0.5) / 100 * mult
        v = sum(C.b76_vega(r["S0"], K, iv, 7 / C.YEAR) for K, iv in ((r["K_C"], r["iv_C"]), (r["K_P"], r["iv_P"])))
        cut.append(r["q"] * v * g)
    cut = pl.Series("cut", cut)
    cols = [c for c in e.columns if c.startswith("short_") and c.endswith(("_b", "_x"))]
    e = e.with_columns(cut).with_columns([(pl.col(c) - pl.col("cut")).alias(c) for c in cols] +
                                         [(pl.col(c) + pl.col("cut")).alias(c) for c in e.columns if c.startswith("long_")]).drop("cut")
    return pl.concat([o12.filter(pl.col("cell") != "E7"), e.select(o12.columns)], how="vertical")


def o2_family(o12: pl.DataFrame) -> dict:
    sig = RN.o1_signals(o12)
    o2 = RN.run_o2(o12, sig)
    names = list(o2["variants"])
    fb = RN.family_block(o2["streams"], names)
    out = {"wf": {k: v for k, v in fb["wf"].items() if k != "picks"}, "pbo": fb["pbo"]}
    for k in ("O2_AO_E7_D24_MCHASE", "O2_G_E7_D24_TAKER", "O2_G_E7_BAND10_MSKIP", "O2_G_E7_GAM2_MCHASE", "O2_AO_E7_D24_TAKER"):
        out[k] = o2["variants"][k]["stats"]
    x, w = fb["wf_stream"]
    out["wf_per_year"] = RN.per_year(np.nan_to_num(x, nan=0.0), w)
    return out, fb, o2


def main() -> int:
    o12 = pl.read_parquet(OUT / "o12.parquet")
    res = {}
    # R3 on the registered build
    base, fb, o2 = o2_family(o12)
    from ai_trader.research.optw1.run import walk_forward
    names = list(o2["streams"])
    allw = sorted({w for k in names for w in o2["streams"][k][1]})
    al = {}
    for k in names:
        x, w = o2["streams"][k]
        idx = {ww: i for i, ww in enumerate(w)}
        al[k] = np.array([x[idx[ww]] if ww in idx else np.nan for ww in allw])
    wf = walk_forward(al, allw)
    contrib = defaultdict(float)
    by_year = defaultdict(lambda: defaultdict(int))
    pick_of = {}
    for m, nm in wf["picks"]:
        pick_of[m[:7]] = nm
    for w, v in zip(allw, wf["stream"], strict=True):
        if not np.isfinite(v):
            continue
        nm = pick_of.get(f"{w:%Y-%m}", wf["ho_pick"] if w >= RN.CUT else None)
        contrib[nm] += float(v)
        by_year[w.year][nm] += 1
    res["R3_wf_contrib_pct"] = dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))
    res["R3_wf_weeks_by_year"] = {y: dict(v) for y, v in by_year.items()}
    res["R3_picks"] = wf["picks"]
    # R1 haircut 1.0x and 1.5x the BTC gap
    for mult in (1.0, 1.5):
        r, _, _ = o2_family(haircut(o12, mult))
        res[f"R1_eth_haircut_x{mult}"] = r
    res["R1_registered"] = base
    # R2 1.5x costs for the E7 hedge variants of the WF picks
    from ai_trader.research import optx_data as D
    from ai_trader.research.optw1 import build as B
    from ai_trader.research.optx_build import half_beta

    L = D.lake()
    c = B.Coin("ETH", L, half_beta())
    e = o12.filter(pl.col("cell") == "E7").sort("entry")
    sigE = RN.o1_signals(o12)["E7"]
    s = sigE["s_dm_M2"].to_numpy().astype(float)
    gate = np.isfinite(s) & (s > 0.25)
    rows = []
    from ai_trader.research.optx_build import straddle_entry
    for r, g in zip(sigE.iter_rows(named=True), gate, strict=True):
        if not g:
            continue
        E = r["entry"]
        t0 = D.ms_of(E)
        S = c.path(t0, 7)
        st = straddle_entry(B.LightCtx(c), E, float(S[0]))
        legs = B.legs_from_entry(st, r["q"], -1, 168)
        out = {"week": r["week"], "entry": E}
        for sc, ex in (("BAND10", "MSKIP"), ("BAND10", "MCHASE"), ("GAM2", "MCHASE"), ("D24", "TAKER")):
            out[f"{sc}_{ex}_x"] = B.run_legs(c, legs, S, t0, 168, r["q"], r["iv_sig"], sc, ex, 1.5)["net"]
            out[f"{sc}_{ex}_b"] = B.run_legs(c, legs, S, t0, 168, r["q"], r["iv_sig"], sc, ex, 1.0)["net"]
        rows.append(out)
    d = pl.DataFrame(rows)
    weeks = RN.fridays(min(w for w, ok in zip(sigE["week"].to_list(), np.isfinite(s), strict=True) if ok), sigE["week"].max())
    for col in [k for k in d.columns if k.endswith(("_x", "_b"))]:
        x = RN.weekly(d, col, np.ones(d.height, bool), weeks)
        res[f"R2_G_E7_{col}"] = RN.stats(x, weeks)
    (OUT / "robust.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: (vv if not isinstance(vv, dict) else "...") for kk, vv in v.items()}) for k, v in res.items()}, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
