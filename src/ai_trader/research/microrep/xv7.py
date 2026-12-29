"""REP-RV4-XV7 and TRT-RV4HL on the xvenue tape (data/research/microrep/xv_minutes.parquet, extracted in the premise from
data/journal/xvenue, minutes 2026-11-15 .. 2026-12-29 20:00 UTC).

b = 1e4 ln(mid_venue / mid_Bybit-perp) per minute, NaN unless both legs have a mid and no poll error in that row. Spikes and
the clipped 60-minute closure: common.xv_events (trailing 60-min median / raw MAD, >= 3 MAD and >= 5 bp, events more than 60
minutes apart, closure at +60 min clipped to [0, 1]).

REP-RV4-XV7: pooled over the six XV7 venues (OKX, Coinbase, Hyperliquid, Deribit, Bybit spot, Upbit), per part (A < 12-08
<= B): mean clipped closure, coin-day cluster bootstrap and CR1 companion; supports a part iff p(mean > 0.5) < 0.05 and mean
>= 0.6; contradicts iff p(mean < 0.6) < 0.05. Per-venue arms with Holm over the six. Parent-rule arm (descriptive): H-RV4's
own rule rescaled to the 1-minute clock (trailing 1-day mean / sd, min half, |z| >= 3, 60-min separation and horizon; median
over pairs, one-sample t).
TRT-RV4HL: coin-venue pairs on all seven non-reference venues with >= 10 spikes in each part; Spearman of the part-A and
part-B mean clipped closure; permutation p and Fisher z; within-venue partial (descriptive).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.microrep.xv7
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.microrep import common as C
from ai_trader.research.microrep.premise import coin_series, xv_part


def events() -> pl.DataFrame:
    df = pl.read_parquet(C.OUT / "xv_minutes.parquet")
    rows, parent = [], []
    for v in C.VENUES_ALL:
        for coin in C.COINS:
            t, b = coin_series(df, coin, v)
            if not np.isfinite(b).any():
                continue
            rows += [{"venue": v, "coin": coin, **e} for e in C.xv_events(t, b)]
            bf = b / 1e4                                   # RV4's rule on the log ratio (scale-free z)
            parent += [{"venue": v, "coin": coin, **e} for e in C.rv4_events(t, bf, 1440, 720, 60, 60)]
    E = pl.DataFrame(rows).with_columns(pl.Series("part", xv_part(np.array([r["ms"] for r in rows]))), (pl.col("ms") // C.DAY).alias("day"))
    Pp = pl.DataFrame(parent).with_columns(pl.Series("part", xv_part(np.array([r["ms"] for r in parent]))))
    E.write_parquet(C.guard(C.OUT / "xv_events.parquet"))
    Pp.write_parquet(C.guard(C.OUT / "xv_parent_events.parquet"))
    return E, Pp


def _seg(E: pl.DataFrame, seed: int) -> dict:
    out = {}
    for i, p in enumerate(("A", "B")):
        g = E.filter(pl.col("part") == p).group_by(["coin", "day"]).agg(pl.col("Rc").sum().alias("s"), pl.len().alias("n"))
        r = C.seg_test(g["s"].to_numpy(), g["n"].to_numpy(), C.H0_XV, C.MATERIAL_XV, seed=seed + i)
        sub = E.filter(pl.col("part") == p)
        r.update(events=sub.height, coins=int(sub["coin"].n_unique()) if sub.height else 0,
                 median_R_unclipped=float(sub["R"].median()) if sub.height else None,
                 share_R_ge_half=float((sub["R"] >= 0.5).mean()) if sub.height else None,
                 median_abs_exc_bp=float(sub["exc_bp"].abs().median()) if sub.height else None)
        out[p] = r
    v, seg = C.overall(out)
    out.update(verdict=v, segment_verdicts=seg, pass_=all(out[p]["pass"] for p in ("A", "B")), contra=any(out[p]["contra"] for p in ("A", "B")),
               decisive_p=max(out[p]["p_gt"] for p in ("A", "B")), decisive_p_analytic=max(out[p]["p_gt_analytic"] for p in ("A", "B")))
    return out


def parent_arm(Pp: pl.DataFrame) -> dict:
    out = {}
    for p in ("A", "B"):
        g = Pp.filter(pl.col("part") == p).group_by(["venue", "coin"]).agg(pl.col("R").median().alias("med"), pl.len().alias("n")).filter(pl.col("n") >= 10)
        meds = g["med"].to_numpy()
        if len(meds) >= 2:
            tt = stats.ttest_1samp(meds - 0.5, 0.0)
            out[p] = {"n_pairs": len(meds), "median_over_pairs": float(np.median(meds)), "t": float(tt.statistic),
                      "p_gt": float(stats.t.sf(tt.statistic, len(meds) - 1)), "n_events": int(g["n"].sum())}
        else:
            out[p] = {"n_pairs": int(len(meds))}
    return out


def run() -> dict:
    C.gate()
    E, Pp = events()
    E7 = E.filter(pl.col("venue").is_in(C.VENUES_XV7))
    pooled = _seg(E7, C.SEED)
    venues = {v: _seg(E7.filter(pl.col("venue") == v), C.SEED + 10 * (i + 1)) for i, v in enumerate(C.VENUES_XV7)}
    hp = C.holm({v: venues[v]["decisive_p"] for v in C.VENUES_XV7})
    hpa = C.holm({v: venues[v]["decisive_p_analytic"] for v in C.VENUES_XV7})
    for v in C.VENUES_XV7:
        venues[v]["holm"] = hp[v]
        venues[v]["holm_analytic"] = hpa[v]
        venues[v]["passes_after_holm"] = bool(venues[v]["pass_"] and hp[v] is not None and hp[v] < 0.05)
    binance = _seg(E.filter(pl.col("venue") == "bn"), C.SEED + 99)
    xv7 = {k: pooled[k] for k in ("verdict", "segment_verdicts", "pass_", "contra", "decisive_p", "decisive_p_analytic")} | {
        "pooled": pooled, "venues": venues, "binance_descriptive": binance, "parent_rule_arm": parent_arm(Pp.filter(pl.col("venue").is_in(C.VENUES_XV7))),
        "parent_rule_arm_binance": parent_arm(Pp.filter(pl.col("venue") == "bn"))}
    # TRT-RV4HL
    g = E.group_by(["venue", "coin", "part"]).agg(pl.col("Rc").mean().alias("c"), pl.len().alias("n"))
    w = g.pivot(on="part", index=["venue", "coin"], values=["c", "n"])
    w = w.filter((pl.col("n_A") >= C.RV4HL_MIN_EVENTS) & (pl.col("n_B") >= C.RV4HL_MIN_EVENTS)).sort(["venue", "coin"])
    tr = C.spearman_trait(w["c_A"].to_numpy(), w["c_B"].to_numpy(), C.RHO_MIN_RV4HL, groups=w["venue"].to_list())
    w7 = w.filter(pl.col("venue").is_in(C.VENUES_XV7))
    tr7 = C.spearman_trait(w7["c_A"].to_numpy(), w7["c_B"].to_numpy(), C.RHO_MIN_RV4HL, seed=C.SEED + 7, groups=w7["venue"].to_list())
    hl = {"verdict": "supports" if tr["pass"] else "contradicts" if tr["contra"] else "inconclusive", "pass_": tr["pass"], "contra": tr["contra"],
          "decisive_p": tr["p_perm"], "decisive_p_analytic": tr["p_fisher"], "test": tr, "xv7_venues_only_descriptive": tr7,
          "pairs": [{"venue": r["venue"], "coin": r["coin"], "A": r["c_A"], "B": r["c_B"], "nA": r["n_A"], "nB": r["n_B"]} for r in w.iter_rows(named=True)],
          "venue_means": {v: {"A": float(w.filter(pl.col("venue") == v)["c_A"].mean()), "B": float(w.filter(pl.col("venue") == v)["c_B"].mean())}
                          for v in sorted(set(w["venue"].to_list()))}}
    out = {"REP-RV4-XV7": xv7, "TRT-RV4HL": hl, "events_total": E.height}
    C.save("res_xv.json", out)
    return out


if __name__ == "__main__":
    r = run()
    x, h = r["REP-RV4-XV7"], r["TRT-RV4HL"]
    print(json.dumps(C.jsonable({"XV7": {"verdict": x["verdict"], "A": {k: x["pooled"]["A"][k] for k in ("mean", "lb95", "p_gt", "p_gt_analytic", "events")},
                                         "B": {k: x["pooled"]["B"][k] for k in ("mean", "lb95", "p_gt", "p_gt_analytic", "events")},
                                         "venues": {v: [x["venues"][v]["verdict"], x["venues"][v]["A"]["mean"], x["venues"][v]["B"]["mean"]] for v in C.VENUES_XV7}},
                                 "RV4HL": {"verdict": h["verdict"], **{k: h["test"][k] for k in ("n", "rho", "p_perm", "p_fisher", "fisher_lo90")}}}), indent=1))
