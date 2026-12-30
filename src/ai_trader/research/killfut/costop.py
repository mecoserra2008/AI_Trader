"""D-COSTOP-ERA: the co-stop ratio and the stress-correlation share by crypto era (descriptive).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name killfut --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.costop     # -> D-COSTOP-ERA.json

Frozen rows, read only: REP-CORRST-BN's data/research/stresscorr/rep_rows.parquet (Binance bn1h) and H-AUD-CORR's
data/research/gateaud/corr_rows.parquet (Bybit lake). RB-1: gateaud.corr.segment_stat on those rows reproduces res_rep.json
(0.7255 / 0.4855; co-stop 0.6295 / 0.6164) and res_corr.json (0.8593 / 0.7175; 0.758 / 0.774) exactly, and the Forbes-
Rigobon reading reproduces res_rep's arm / posthoc_fr.json. Eras (Monday origins; outcome = next 720 h): 2021 (Binance from
2021-04-05, Bybit from 2021-01-04) .. 2022-12-31, 2023-01-01 .. 2024-12-31, 2025-01-01 .. 2026-05-25 (the IS end), HO
2026-07-06 .. 11-23. Per era and venue: co-stop rate of non-btc_beta and btc_beta coins (co_stops / BTC down hours), their
ratio with a circular block bootstrap over origins (block min(8, T // 4), 2,000 draws) and a 90 % interval, the share of
non-btc_beta coin-origins with stress correlation > 0.7 (segment_stat), and the Forbes-Rigobon-adjusted share.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C

ERA_BOUNDS = (("2021_2022", (2021, 1, 1), (2023, 1, 1)), ("2023_2024", (2023, 1, 1), (2025, 1, 1)), ("2025_2026H1", (2025, 1, 1), (2026, 5, 26)))
B = 2000


def _ms(t) -> int:
    from ai_trader.research.stresscorr import common as SC

    return SC.ms(*t)


def fr_delta(ts: np.ndarray, r_btc: np.ndarray, st: np.ndarray, origins: list[int], w: int = 720) -> dict:
    dl = {}
    for o in origins:
        i = int(np.searchsorted(ts, o))
        x, s = r_btc[i:i + w], st[i:i + w]
        ok = np.isfinite(x)
        dl[o] = float(np.nanvar(x[s & ok]) / np.nanvar(x[ok]) - 1.0)
    return dl


def with_fr(df: pl.DataFrame, dl: dict) -> pl.DataFrame:
    d2 = df.with_columns(pl.col("origin").replace_strict(dl, return_dtype=pl.Float64, default=None).alias("delta"))
    return d2.with_columns((pl.col("stress_corr") / (1 + pl.col("delta") * (1 - pl.col("stress_corr") ** 2)).sqrt()).alias("rho_fr"))


def ratio_boot(df: pl.DataFrame, lo: int, hi: int, seed: int) -> dict:
    from ai_trader.research.stresscorr import common as SC

    q = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & pl.col("stress_corr").is_not_null())
    nb = q.filter(~pl.col("btc_beta")).group_by("origin").agg(pl.col("co_stops").sum().alias("c"), pl.col("btc_down_hours").sum().alias("d"))
    bb = q.filter(pl.col("btc_beta") & ~pl.col("unknown")).group_by("origin").agg(pl.col("co_stops").sum().alias("c"), pl.col("btc_down_hours").sum().alias("d"))
    j = nb.join(bb, on="origin", how="full", suffix="_b", coalesce=True).fill_null(0).sort("origin")
    cn, dn, cb, db = (j[k].to_numpy().astype(float) for k in ("c", "d", "c_b", "d_b"))
    T = len(cn)
    if T < 5 or db.sum() <= 0 or dn.sum() <= 0:
        return {"origins": T, "ratio": None}
    L = SC.block_len(T)
    rng = np.random.default_rng(seed)
    out = np.full(B, np.nan)
    for b in range(B):
        ix = SC.circ_block_index(T, L, rng)
        rn, rb = cn[ix].sum() / max(dn[ix].sum(), 1e-12), cb[ix].sum() / max(db[ix].sum(), 1e-12)
        out[b] = rn / rb if rb > 0 else np.nan
    out = out[np.isfinite(out)]
    return {"origins": T, "block": L, "ratio": float((cn.sum() / dn.sum()) / (cb.sum() / db.sum())), "ratio_q05": float(np.quantile(out, 0.05)),
            "ratio_q95": float(np.quantile(out, 0.95))}


def era_table(df: pl.DataFrame, dl: dict, segs: dict, seed: int) -> dict:
    from ai_trader.research.gateaud import corr as G

    d2 = with_fr(df, dl)
    out = {}
    for k, (nm, (lo, hi)) in enumerate(segs.items()):
        s = G.segment_stat(df, lo, hi)
        q = d2.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_not_null())
        rb = ratio_boot(df, lo, hi, seed + k)
        out[nm] = {"from": C.iso(lo), "to": C.iso(hi), "origins": s["origins"], "coin_origins": s["n"], "symbols": s["symbols"],
                   "co_stop_rate_non_btc_beta": s["co_stop_rate_non_btc_beta"], "co_stop_rate_btc_beta": s["co_stop_rate_btc_beta"],
                   "co_stop_ratio": s["co_stop_ratio"], "co_stop_ratio_q05": rb.get("ratio_q05"), "co_stop_ratio_q95": rb.get("ratio_q95"),
                   "share_gt_0.7": s["share"], "share_lb95": s["lb95"], "share_ub95": s["ub95"],
                   "share_fr_gt_0.7": float((q["rho_fr"] > 0.7).mean()) if q.height else None,
                   "median_fr_delta": float(np.median([dl[o] for o in q["origin"].unique().to_list() if o in dl])) if q.height else None,
                   "share_btc_beta_gt_0.7": s["share_btc_beta_above_0.7_in_stress"]}
    return out


def run() -> dict:
    from ai_trader.research.gateaud import common as GC
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.stresscorr import common as SC
    from ai_trader.research.stresscorr import data as SD

    out = {"id": "D-COSTOP-ERA", "rb1": {}, "venues": {}}
    # ---- Binance (REP-CORRST-BN rows)
    bn = pl.read_parquet(C.R / "stresscorr" / "rep_rows.parquet")
    ref = C.load_json(C.R / "stresscorr" / "res_rep.json")["segments"]
    Q = SD.build_panel("bn", [SC.BTC], SC.ms(2021, 1, 1), SC.BN_DATA_END)
    st = SD.stress_for(Q)
    dl = fr_delta(Q["ts"], Q["R"][:, 0], st, bn["origin"].unique().to_list())
    rb_bn = {}
    for seg, (lo, hi) in (("IS", SC.REP_IS), ("HO", SC.REP_HO)):
        s = G.segment_stat(bn, lo, hi)
        q = with_fr(bn, dl).filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_not_null())
        r0 = ref[seg]
        rb_bn[seg] = {"share": [s["share"], r0["stat"]["share"]], "co_stop_ratio": [s["co_stop_ratio"], r0["stat"]["co_stop_ratio"]],
                      "share_fr": [float((q["rho_fr"] > 0.7).mean()), r0["arm_fr_posthoc_reading"]["share_fr"]]}
    ok_bn = all(abs(a - b) < 1e-12 for v in rb_bn.values() for a, b in v.values())
    out["rb1"]["binance_REP-CORRST-BN"] = {"ok": ok_bn, **rb_bn}
    # ---- Bybit (H-AUD-CORR rows)
    by = pl.read_parquet(C.R / "gateaud" / "corr_rows.parquet")
    refc = C.load_json(C.R / "gateaud" / "res_corr.json")
    reff = C.load_json(C.R / "gateaud" / "posthoc_fr.json")
    lts, lr = SD.lake_btc_returns()
    lst = SD.stress_from_returns(lr)
    dlb = fr_delta(lts, lr, lst, by["origin"].unique().to_list())
    rb_by = {}
    for seg, (lo, hi) in (("IS", GC.CORR_IS), ("HO", GC.CORR_HO)):
        s = G.segment_stat(by, lo, hi)
        q = with_fr(by, dlb).filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_not_null())
        rb_by[seg] = {"share": [s["share"], refc[seg]["share"]], "co_stop_ratio": [s["co_stop_ratio"], refc[seg]["co_stop_ratio"]],
                      "share_fr": [float((q["rho_fr"] > 0.7).mean()), reff[seg]["share_fr"]]}
    ok_by = all(abs(a - b) < 1e-12 for v in rb_by.values() for k, (a, b) in v.items() if k != "share_fr")
    ok_by_fr = all(abs(v["share_fr"][0] - v["share_fr"][1]) < 1e-12 for v in rb_by.values())
    out["rb1"]["bybit_H-AUD-CORR"] = {"ok": ok_by, "fr_ok": ok_by_fr, **rb_by}
    C.log(f"[costop] RB-1 binance {ok_bn}, bybit {ok_by} (FR {ok_by_fr})")
    if not (ok_bn and ok_by):
        C.save("D-COSTOP-ERA.json", out)
        raise SystemExit("RB-1 failed")
    segs_bn = {"2021-04_2022": (SC.REP_IS[0], _ms((2023, 1, 1))), "2023_2024": (_ms((2023, 1, 1)), _ms((2025, 1, 1))),
               "2025_2026H1": (_ms((2025, 1, 1)), SC.REP_IS[1]), "IS_all": SC.REP_IS, "HO": SC.REP_HO}
    segs_by = {"2021_2022": (GC.CORR_IS[0], _ms((2023, 1, 1))), "2023_2024": (_ms((2023, 1, 1)), _ms((2025, 1, 1))),
               "2025_2026H1": (_ms((2025, 1, 1)), GC.CORR_IS[1]), "IS_all": GC.CORR_IS, "HO": GC.CORR_HO}
    out["venues"]["binance"] = era_table(bn, dl, segs_bn, C.SEED + 600)
    out["venues"]["bybit"] = era_table(by, dlb, segs_by, C.SEED + 700)
    out["result"] = "descriptive"
    C.save("D-COSTOP-ERA.json", out)
    for v, t in out["venues"].items():
        for k, r in t.items():
            C.log(f"[costop] {v} {k}: ratio {r['co_stop_ratio']} [{r['co_stop_ratio_q05']}, {r['co_stop_ratio_q95']}], share {r['share_gt_0.7']:.3f}, FR {r['share_fr_gt_0.7']}")
    return out


if __name__ == "__main__":
    run()
    sys.exit(0)
