"""OPTW3 statistics (registered block OPTW3): per-block verdict statistics, placebos, neighbourhoods, DSR / BH, the section-3a
Book v1c tests and the cross-block ranking.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name optw3_an -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.optw3.analyse [o4 o7 o8 o9 o10 bk]
      -> data/research/optw3/results_<block>.json
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw2 import stats as ST
from ai_trader.research.optw3 import common as CM
from ai_trader.research.optw3 import sim as SM
from ai_trader.research.volmon import sizing as Z

COINS = ("BTC", "ETH")
REPS = 2000
SEED = 20261227
END = CM.LAST_EXPIRY
START = {c: CM.FIRST_FRI[c] for c in COINS}
N_OPTW3 = {"o4": 15, "o7": 14, "o8": 12, "o9": 14, "o10": 26}          # registered variant counts (report)
N_TRIALS = CM.N_PRIOR + sum(N_OPTW3.values())


def _f(x):
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (date, datetime)):
        return str(o)
    return _f(o)


def dump(name: str, res: dict) -> None:
    (CM.OUT / f"results_{name}.json").write_text(json.dumps(clean(res), indent=1, default=str), encoding="utf-8")


def wstats(x: np.ndarray, weeks: list[date]) -> dict:
    return ST.seg_stats(x, weeks, 4, 52.0)


def verdict(st: dict, placebo_ok=None, model_st: dict | None = None) -> dict:
    v = ST.verdict(st, placebo_ok)
    if model_st is not None and (v["verdict"] == "supports" or v["tier_3a"]):
        ok = model_st["IS"].get("mean") is not None and np.isfinite(model_st["IS"]["mean"]) and model_st["IS"]["mean"] > 0
        if not ok:
            v = {**v, "verdict": "inconclusive" if v["verdict"] == "supports" else v["verdict"], "tier_3a": False, "all_model_fail": True}
    return v


def book_rule(is_: dict, ho: dict, p_key_pos: str = "p_le0", p_key_neg: str = "p_ge0") -> dict:
    """Book-level rule on paired-bootstrap results {diff, p_le0, p_ge0}."""
    d_i, d_h = is_.get("diff", is_.get("delta")), ho.get("diff", ho.get("delta"))
    sup = d_i > 0 and is_[p_key_pos] < 0.05 and d_h > 0 and ho[p_key_pos] < 0.05
    t3a = d_i > 0 and is_[p_key_pos] < 0.15 and d_h > 0
    con = d_i < 0 and is_[p_key_neg] < 0.05 and d_h <= 0
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "tier_3a": bool(t3a or sup)}


def dsr(x: np.ndarray, var_sr: float, ppy: float = 52.0) -> dict:
    return ST.deflated_sharpe(x, N_TRIALS, var_sr, ppy)


def seg_mask(days: list[date]) -> dict:
    return {"IS": np.array([d < CM.CUT for d in days]), "HO": np.array([d >= CM.CUT for d in days])}


def load(block: str, coin: str, kind: str) -> pl.DataFrame | None:
    p = CM.OUT / f"{block}_{coin}_{kind}.parquet"
    return pl.read_parquet(p) if p.exists() else None


# ====================================================================== O4
def a4() -> dict:
    res: dict = {"n_trials_dsr": N_TRIALS}
    tr = {c: load("o4", c, "tr") for c in COINS}
    dl = {c: load("o4", c, "dl") for c in COINS}
    sg = {c: load("o4", c, "sig") for c in COINS}

    def dirs(c: str, T: int, k: float, mode: str) -> dict:
        s = sg[c]
        col = "rr30" if T == 35 else "rr7"
        out = {}
        for r in s.iter_rows(named=True):
            zr, ze = r[f"zr_{col}"], r[f"ze_{col}"]
            fz = lambda v: v is not None and np.isfinite(v)
            if mode == "both":
                ok = fz(zr) and fz(ze)
                dd = 1 if ok and zr <= -k and ze <= -k else (-1 if ok and zr >= k and ze >= k else 0)
            elif mode == "zr":
                dd = 1 if fz(zr) and zr <= -k else (-1 if fz(zr) and zr >= k else 0)
            else:
                dd = 1 if fz(ze) and ze <= -k else (-1 if fz(ze) and ze >= k else 0)
            out[r["day"]] = dd
        return out

    def sid_map(c: str, T: int, hedge: str) -> dict:
        t = tr[c].filter((pl.col("T") == T) & (pl.col("hedge") == hedge))
        return {(r[0], r[1]): r[2] for r in t.select("entry", "dir", "sid").iter_rows()}

    def book(T: int, k: float, mode: str, hedge: str, emode: str = "hier", dir_override: dict | None = None):
        per, picks = {}, {}
        for c in COINS:
            dmap = dir_override[c] if dir_override else dirs(c, T, k, mode)
            sm = sid_map(c, T, hedge)
            sids = [sm[(d, dd)] for d, dd in dmap.items() if dd != 0 and (d, dd) in sm]
            picks[c] = (dmap, sids)
            per[c] = SM.series(tr[c], dl[c], sids, emode)
        x, w = SM.pooled_weekly(per, START, END)
        return x, w, per, picks

    cells = {}
    for k in (0.75, 1.0, 1.5):
        for T in (35, 7):
            for hedge in ("BAND10_MCHASE", "D24_TAKER"):
                x, w, _, _ = book(T, k, "both", hedge)
                cells[f"k{k}_T{T}_{hedge}"] = wstats(x, w)
    res["neighbourhood"] = cells
    pis = {n: v["IS"]["p"] for n, v in cells.items()}
    res["neighbourhood_bh_q"] = ST.bh(pis)
    srs = [v["IS"]["sr_w"] for v in cells.values() if v["IS"].get("sr_w") is not None and np.isfinite(v["IS"]["sr_w"])]
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 2 else 0.01
    # primary + variants
    specs = {"H-OPTW3-4": (35, 1.0, "both"), "H-OPTW3-4b": (35, 1.0, "zr"), "H-OPTW3-4c": (35, 1.0, "ze"), "H-OPTW3-4d": (7, 1.0, "both")}
    rng = np.random.default_rng(SEED)
    streams = {}
    for hid, (T, k, mode) in specs.items():
        x, w, per, picks = book(T, k, mode, "BAND10_MCHASE")
        xm, wm, _, _ = book(T, k, mode, "BAND10_MCHASE", "model")
        x14, _, _, _ = book(T, k, mode, "BAND10_MCHASE", "model14")
        x240, _, _, _ = book(T, k, mode, "BAND10_MCHASE", "hier240")
        st, stm = wstats(x, w), wstats(xm, wm)
        # placebos on tranche totals (net_hier), IS entries
        plac = placebo4(tr, picks, T, rng)
        v = verdict(st, plac["ok"], stm)
        # decomposition of active tranches
        dec = {}
        for c in COINS:
            t = tr[c].filter(pl.col("sid").is_in(picks[c][1]))
            for s_ in ("IS", "HO"):
                g = t.filter((pl.col("entry") < CM.CUT) if s_ == "IS" else (pl.col("entry") >= CM.CUT))
                if g.height:
                    dec[f"{c}_{s_}"] = {"n": g.height, "opt_mid": g["opt_mid"].mean() / CM.CAP * 100, "hedge_pnl": g["hedge_pnl"].mean() / CM.CAP * 100,
                                        "funding_paid": g["funding"].mean() / CM.CAP * 100, "hedge_cost": g["hedge_cost"].mean() / CM.CAP * 100,
                                        "opt_cost_hier": g["cost_hier"].mean() / CM.CAP * 100, "opt_cost_model": g["cost_model"].mean() / CM.CAP * 100,
                                        "net_hier": g["net_hier"].mean() / CM.CAP * 100, "print_share": g["n_print"].sum() / max(g["n_legs"].sum(), 1),
                                        "n_long_rr": int((t.filter(pl.col("entry").is_in(g["entry"]))["dir"] > 0).sum()) if "dir" in t.columns else None}
        res[hid] = {"stats": st, "stats_all_model": stm, "stats_model14": wstats(x14, w), "stats_hier240": wstats(x240, w), "placebo": plac,
                    "verdict": v, "decomposition": dec, "dsr": dsr(x[np.array([d < CM.CUT for d in w])], var_sr),
                    "active_weeks": {s_: int(np.sum((x != 0) & m)) for s_, m in seg_mask(w).items()},
                    "per_year": per_year(x, w)}
        streams[hid] = SM.pooled_daily_frac(per, START, END)
    # 4a payment: always-on long RR (dir +1), T35, BAND10 maker, gross at mid per vega (vol pts)
    pay = []
    for c in COINS:
        t = tr[c].filter((pl.col("T") == 35) & (pl.col("hedge") == "BAND10_MCHASE") & (pl.col("dir") == 1))
        pay.append(t.select("entry", (pl.col("gross_mid") / (pl.col("vega_book") / 100)).alias("vp"), (pl.col("gross_mid") / CM.CAP * 100).alias("pc"),
                            (pl.col("opt_mid") / CM.CAP * 100).alias("opt"), (pl.col("hedge_pnl") / CM.CAP * 100).alias("hp"),
                            (pl.col("funding") / CM.CAP * 100).alias("fund")).with_columns(pl.lit(c).alias("coin")))
    P = pl.concat(pay)
    wk = P.group_by("entry").agg(pl.col("vp").mean(), pl.col("pc").mean()).sort("entry")
    st_vp = wstats(wk["vp"].to_numpy(), wk["entry"].to_list())
    st_pc = wstats(wk["pc"].to_numpy(), wk["entry"].to_list())
    zq = {}
    sall = pl.concat([sg[c].select("day", "zr_rr30").with_columns(pl.lit(c).alias("coin")) for c in COINS])
    j = P.join(sall, left_on=["entry", "coin"], right_on=["day", "coin"], how="left").filter(pl.col("zr_rr30").is_finite())
    if j.height > 20:
        qs = np.quantile(j["zr_rr30"].to_numpy(), [0.2, 0.4, 0.6, 0.8])
        jj = j.with_columns(pl.col("zr_rr30").map_elements(lambda v: int(np.searchsorted(qs, v)), return_dtype=pl.Int64).alias("q"))
        zq = {int(r[0]): {"n": r[1], "mean_vp": r[2]} for r in jj.group_by("q").agg(pl.len(), pl.col("vp").mean()).sort("q").iter_rows()}
    res["H-OPTW3-4a"] = {"stats_volpts": st_vp, "stats_pct_cap": st_pc, "verdict": ST.verdict(st_vp), "by_zr_quintile_IS_and_HO": zq,
                         "per_year_volpts": per_year(wk["vp"].to_numpy(), wk["entry"].to_list()),
                         "components_mean_pct_cap": {"opt_mid": P["opt"].mean(), "hedge_pnl": P["hp"].mean(), "funding_paid": P["fund"].mean()}}
    # persistence (D-OPTW3-4p)
    pers = {}
    for c in COINS:
        s = sg[c]
        for col in ("rr30", "zr_rr30", "ze_rr30"):
            x = s[col].to_numpy().astype(float)
            ok = np.isfinite(x[1:]) & np.isfinite(x[:-1])
            pers[f"{c}_{col}"] = float(np.corrcoef(x[1:][ok], x[:-1][ok])[0, 1]) if ok.sum() > 20 else None
        pers[f"{c}_corr_rr30_rs"] = float(np.corrcoef(*[s[k].to_numpy()[np.isfinite(s["rr30"].to_numpy()) & np.isfinite(s["rs"].to_numpy())] for k in ("rr30", "rs")])[0, 1])
    res["persistence_ar1"] = pers
    res["coverage"] = coverage(tr)
    res["book"] = {hid: CM.book_test(s, date(2021, 1, 1)) for hid, s in streams.items()}
    res["book_volscaled"] = {hid: CM.book_test(s, date(2021, 1, 1), volscale=True) for hid, s in streams.items()}
    return res


def placebo4(tr: dict, picks: dict, T: int, rng) -> dict:
    """SIGN: random direction per active IS tranche (both directions simulated), mean tranche net vs actual. TIME SHIFT: each
    coin's direction series circularly shifted by 8 .. N-8 weeks; mean net per coin-Friday (flat = 0) vs actual."""
    act_vals, alt_vals, all_rows = [], [], []
    for c in COINS:
        t = tr[c].filter((pl.col("T") == T) & (pl.col("hedge") == "BAND10_MCHASE"))
        tot = {(r[0], r[1]): r[2] / CM.CAP * 100 for r in t.select("entry", "dir", "net_hier").iter_rows()}
        dmap = picks[c][0]
        days = sorted(d for d in dmap if d < CM.CUT and d >= CM.FIRST_FRI[c])
        for d in days:
            dd = dmap[d]
            if dd != 0 and (d, dd) in tot and (d, -dd) in tot:
                act_vals.append(tot[(d, dd)])
                alt_vals.append(tot[(d, -dd)])
        all_rows.append((c, days, [dmap[d] for d in days], tot))
    out = {}
    if len(act_vals) >= 5:
        a, b = np.array(act_vals), np.array(alt_vals)
        act = float(a.mean())
        sims = np.array([np.where(rng.random(len(a)) < 0.5, a, b).mean() for _ in range(REPS)])
        out["sign"] = {"p": float(np.mean(sims >= act)), "actual": act, "placebo_mean": float(sims.mean()), "n": len(a)}
    else:
        out["sign"] = {"p": None, "n": len(act_vals)}

    def val(shifts):
        v = []
        for (c, days, ds, tot), k in zip(all_rows, shifts, strict=True):
            ds2 = np.roll(ds, k) if k else ds
            for d, dd in zip(days, ds2, strict=True):
                v.append(tot.get((d, int(dd)), 0.0) if dd != 0 else 0.0)
        return float(np.mean(v)) if v else float("nan")

    act = val([0] * len(all_rows))
    sims = []
    for _ in range(REPS):
        sims.append(val([int(rng.integers(8, max(len(r[1]) - 8, 9))) if len(r[1]) > 20 else 0 for r in all_rows]))
    sims = np.array(sims)
    out["shift"] = {"p": float(np.mean(sims >= act)), "actual": act, "placebo_mean": float(np.nanmean(sims))}
    ps = [out["sign"].get("p"), out["shift"]["p"]]
    out["ok"] = all(p is not None and p < 0.15 for p in ps)
    return out


def per_year(x: np.ndarray, w: list[date]) -> dict:
    out: dict = {}
    for v, d in zip(x, w, strict=True):
        out.setdefault(d.year, []).append(v)
    return {y: {"mean": float(np.mean(v)), "n": len(v)} for y, v in sorted(out.items())}


def coverage(tr: dict) -> dict:
    out = {}
    for c, t in tr.items():
        if t is None:
            continue
        for s_ in ("IS_model_era", "IS_ticks", "HO"):
            if s_ == "IS_model_era":
                g = t.filter(pl.col("entry") < CM.TICK0)
            elif s_ == "IS_ticks":
                g = t.filter((pl.col("entry") >= CM.TICK0) & (pl.col("entry") < CM.CUT))
            else:
                g = t.filter(pl.col("entry") >= CM.CUT)
            if g.height:
                out[f"{c}_{s_}"] = {"tranches": g.height, "print_leg_share": float(g["n_print"].sum() / max(g["n_legs"].sum(), 1)),
                                    "own_mark_share": float(g["n_own_mark"].sum() / max(g["n_legs"].sum(), 1)),
                                    "cross_bp_median": _f(g["cross_bp_med"].drop_nulls().median()) if g["cross_bp_med"].drop_nulls().len() else None,
                                    "lag_min_median": _f(g["lag_med"].drop_nulls().median()) if g["lag_med"].drop_nulls().len() else None,
                                    "cost_hier_mean_usd": float(g["cost_hier"].mean()), "cost_model_mean_usd": float(g["cost_model"].mean())}
    return out


# ====================================================================== O10
def a10() -> dict:
    res: dict = {}
    tr = {c: load("o10", c, "tr") for c in COINS}
    dl = {c: load("o10", c, "dl") for c in COINS}
    bh = {c: load("o10", c, "bh") for c in COINS}
    cells, streams = {}, {}
    for c in COINS:
        b = bh[c].sort("day")
        S = b["S"].to_numpy().astype(float)
        days = b["day"].to_list()
        rbh = {days[i]: S[i + 1] / S[i] - 1 for i in range(len(days) - 1) if np.isfinite(S[i]) and np.isfinite(S[i + 1])}
        for T in (7, 35):
            for dlt in (0.10, 0.25, 0.40):
                for cp in ("C", "P"):
                    t = tr[c].filter((pl.col("T") == T) & (pl.col("delta") == dlt) & (pl.col("cp") == cp))
                    sids = t["sid"].to_list()
                    out = {}
                    for m in ("hier", "model", "model14"):
                        dm = SM.series(tr[c], dl[c], sids, m)
                        x, w = CM.to_weekly(dm, START[c], END)
                        out[m] = (x / CM.CAP * 100, w)
                        if m == "hier":
                            streams[f"{c}_{'CC' if cp == 'C' else 'CSP'}_{int(dlt * 100)}d_{T}"] = {d: v / CM.CAP for d, v in dm.items()}
                    x, w = out["hier"]
                    gm = SM.series(tr[c], dl[c], sids, "hier")
                    # gross at mid by entry week
                    g = t.group_by("entry").agg((pl.col("opt_mid").sum() / CM.CAP * 100).alias("g")).sort("entry")
                    ov = dict(zip(w, x, strict=True))
                    wk = [d for d in w if d in rbh]
                    base = np.array([rbh[d] * 100 for d in wk])
                    o = np.array([ov[d] for d in wk])
                    port = base + o if cp == "C" else o
                    cmp_ = base
                    sh = {}
                    for s_, msk in seg_mask(wk).items():
                        if msk.sum() > 10:
                            idx = Z.sb_indices(int(msk.sum()), REPS, 4.0, SEED)
                            sh[s_] = Z.paired(port[msk], cmp_[msk], lambda v: Z.sharpe(v, 52.0), idx)
                            sh[s_]["sharpe_port"] = Z.sharpe(port[msk], 52.0)
                            sh[s_]["sharpe_bh"] = Z.sharpe(cmp_[msk], 52.0)
                            sh[s_]["maxdd_port"] = CM.max_dd_comp(port[msk] / 100)
                            sh[s_]["maxdd_bh"] = CM.max_dd_comp(cmp_[msk] / 100)
                    cells[f"{c}_{'CC' if cp == 'C' else 'CSP'}_d{int(dlt * 100)}_T{T}"] = {
                        "overlay": wstats(x, w), "overlay_all_model": wstats(*out["model"]), "overlay_model14": wstats(*out["model14"]),
                        "gross_mid_by_entry_week": wstats(g["g"].to_numpy(), g["entry"].to_list()), "vs_bh_sharpe": sh,
                        "print_leg_share": float(t["n_print"].sum() / max(t.height, 1)), "n_tranches": t.height, "per_year": per_year(x, w)}
                    _ = gm
    res["grid"] = cells
    res["grid_bh_q"] = ST.bh({k: v["overlay"]["IS"]["p"] for k, v in cells.items()})
    srs = [v["overlay"]["IS"]["sr_w"] for v in cells.values() if v["overlay"]["IS"].get("sr_w") is not None and np.isfinite(v["overlay"]["IS"]["sr_w"])]
    var_sr = float(np.var(srs, ddof=1))
    p = cells["BTC_CC_d25_T7"]
    res["H-OPTW3-10"] = {"stats": p["overlay"], "stats_all_model": p["overlay_all_model"], "verdict": verdict(p["overlay"], None, p["overlay_all_model"]),
                         "per_year": p["per_year"]}
    tt = tr["BTC"].filter((pl.col("T") == 7) & (pl.col("delta") == 0.25) & (pl.col("cp") == "C"))
    dm = SM.series(tr["BTC"], dl["BTC"], tt["sid"].to_list(), "hier")
    x, w = CM.to_weekly(dm, START["BTC"], END)
    res["H-OPTW3-10"]["dsr"] = dsr(x[np.array([d < CM.CUT for d in w])] / CM.CAP, var_sr)
    # 10a: pooled BTC 25d 7d call and put gross at mid
    gc = cells["BTC_CC_d25_T7"]["gross_mid_by_entry_week"]
    gp = cells["BTC_CSP_d25_T7"]["gross_mid_by_entry_week"]
    tc = tr["BTC"].filter((pl.col("T") == 7) & (pl.col("delta") == 0.25)).group_by("entry").agg((pl.col("opt_mid").sum() / CM.CAP * 100 / 2).alias("g")).sort("entry")
    st_g = wstats(tc["g"].to_numpy(), tc["entry"].to_list())
    res["H-OPTW3-10a"] = {"stats_pooled_call_put": st_g, "verdict": ST.verdict(st_g), "call": gc, "put": gp,
                          "cells_7d": {k: v["gross_mid_by_entry_week"] for k, v in cells.items() if k.endswith("_T7")},
                          "cells_35d": {k: v["gross_mid_by_entry_week"] for k, v in cells.items() if k.endswith("_T35")}}
    sh = p["vs_bh_sharpe"]
    res["H-OPTW3-10b"] = {"sharpe_diff": sh, "verdict": book_rule(sh["IS"], sh["HO"]) if "HO" in sh else None}
    q = cells["BTC_CSP_d25_T7"]
    res["H-OPTW3-10c"] = {"stats": q["overlay"], "stats_all_model": q["overlay_all_model"], "verdict": verdict(q["overlay"], None, q["overlay_all_model"]),
                          "vs_bh_sharpe": q["vs_bh_sharpe"]}
    res["book"] = {k: CM.book_test(streams[k], date(2021, 1, 1)) for k in ("BTC_CC_25d_7", "BTC_CSP_25d_7", "ETH_CC_25d_7", "ETH_CSP_25d_7")}
    res["book_volscaled"] = {k: CM.book_test(streams[k], date(2021, 1, 1), volscale=True) for k in ("BTC_CC_25d_7", "BTC_CSP_25d_7", "ETH_CC_25d_7", "ETH_CSP_25d_7")}
    res["coverage"] = coverage(tr)
    return res


# ====================================================================== O9
def ratio(x: np.ndarray) -> float:
    e = Z.es(x)
    return float(np.mean(x) / abs(e)) if e and np.isfinite(e) and e != 0 else float("nan")


def calmar(x: np.ndarray) -> float:
    eq = np.cumprod(1 + x)
    yrs = len(x) / 365.0
    cagr = eq[-1] ** (1 / yrs) - 1 if eq[-1] > 0 else -1.0
    dd = CM.max_dd_comp(x)
    return float(cagr / abs(dd)) if dd < 0 else float("nan")


def a9() -> dict:
    res: dict = {}
    t = load("o9", "BTC", "tr")
    d = load("o9", "BTC", "dl")
    bmap = CM.v1c_series()
    h0 = CM.FIRST_FRI["BTC"]
    days = [h0 + timedelta(days=i) for i in range((END - h0).days + 1)]
    days = [x for x in days if x in bmap]
    b = np.array([bmap[x] for x in days])
    segm = seg_mask(days)
    # A0 positions for P3
    a0 = pl.read_parquet(CM.ROOT / "data" / "research" / "fundr" / "trades_A0.parquet").filter(pl.col("sym").is_in(["BTCUSDT", "ETHUSDT"]))

    def net_long(day: date) -> bool:
        tms = CM.ms_of(day, 8)
        g = a0.filter((pl.col("entry_ms") <= tms) & (pl.col("exit_ms") > tms))
        return int(g["side"].sum()) > 0 if g.height else False

    def stream(struct: str, T: int, bud: float, mode: str = "hier", only_long: bool = False) -> np.ndarray:
        g = t.filter((pl.col("struct") == struct) & (pl.col("T") == T))
        if only_long:
            g = g.filter(pl.col("entry").map_elements(net_long, return_dtype=pl.Boolean))
        if struct.startswith("BX"):
            norm = {r[0]: bud / r[1] for r in g.select("sid", "long_mid").iter_rows() if r[1] and r[1] > 0}
        else:
            norm = {r[0]: bud / (r[1] + r[2]) for r in g.select("sid", "debit_mid", f"cost_{mode}").iter_rows() if (r[1] + r[2]) > 0}
        dm = SM.series(t, d, list(norm), mode, norm)
        return np.array([dm.get(x, 0.0) for x in days])

    def compare(h: np.ndarray, placebo: bool = False, seed: int = SEED) -> dict:
        out = {}
        for s_, m in segm.items():
            x, y = (b + h)[m], b[m]
            idx = Z.sb_indices(len(x), REPS, 10.0, seed)
            k = float(np.mean(x) / np.mean(y)) if np.mean(y) != 0 else float("nan")
            yk = k * y
            out[s_] = {"ratio": Z.paired(x, y, ratio, idx), "calmar": Z.paired(x, y, calmar, idx), "sharpe": Z.paired(x, y, lambda v: Z.sharpe(v), idx),
                       "ratio_overlay": ratio(x), "ratio_v1c": ratio(y), "mean_overlay": float(np.mean(x) * 365), "mean_v1c": float(np.mean(y) * 365),
                       "hedge_mean_ann": float(np.mean(h[m]) * 365), "hedge_payout_days": int(np.sum(h[m] > 0)),
                       "size_cut_k": k, "overlay_vs_cut": {"maxdd_overlay": CM.max_dd_comp(x), "maxdd_cut": CM.max_dd_comp(yk), "es5_overlay": Z.es(x), "es5_cut": Z.es(yk),
                                                            "worst_week_overlay": Z.worst_week(x), "worst_week_cut": Z.worst_week(yk),
                                                            "worst_month_overlay": worst_month(x, np.array(days)[m]), "worst_month_cut": worst_month(yk, np.array(days)[m])},
                       "corr_hedge_v1c": float(np.corrcoef(h[m], y)[0, 1]) if np.std(h[m]) > 0 else None}
            if placebo and s_ == "IS":
                out[s_]["timing_placebo"] = timing_placebo(h[m], y, out[s_]["ratio"]["diff"])
        return out

    prim = stream("PS25_10", 35, 2e-4)
    pm = stream("PS25_10", 35, 2e-4, "model")
    res["H-OPTW3-9"] = compare(prim, placebo=True)
    res["H-OPTW3-9"]["all_model"] = {s_: {"ratio_diff": ratio((b + pm)[m]) - ratio(b[m])} for s_, m in segm.items()}
    r_ = res["H-OPTW3-9"]
    v = book_rule(r_["IS"]["ratio"], r_["HO"]["ratio"])
    if v["verdict"] == "supports" or v["tier_3a"]:
        ok = r_["IS"]["timing_placebo"]["p"] < 0.15 and r_["all_model"]["IS"]["ratio_diff"] > 0
        if not ok:
            v = {"verdict": "inconclusive", "tier_3a": False, "gate_fail": True}
    res["H-OPTW3-9"]["verdict"] = v
    res["H-OPTW3-9b"] = {"verdict": book_rule(r_["IS"]["calmar"], r_["HO"]["calmar"]), "IS": r_["IS"]["calmar"], "HO": r_["HO"]["calmar"]}
    bx = stream("BX25_10", 35, 2e-4)
    res["H-OPTW3-9c"] = compare(bx, placebo=True)
    res["H-OPTW3-9c"]["verdict"] = book_rule(res["H-OPTW3-9c"]["IS"]["ratio"], res["H-OPTW3-9c"]["HO"]["ratio"])
    p3 = stream("PS25_10", 35, 2e-4, only_long=True)
    res["H-OPTW3-9d"] = compare(p3, placebo=True)
    res["H-OPTW3-9d"]["verdict"] = book_rule(res["H-OPTW3-9d"]["IS"]["ratio"], res["H-OPTW3-9d"]["HO"]["ratio"])
    nb = {}
    for bud in (1e-4, 2e-4, 4e-4):
        for struct in ("PS25_10", "PS20_05"):
            for T in (35, 63):
                h = stream(struct, T, bud)
                c = compare(h)
                nb[f"b{int(bud * 1e4)}_{struct}_T{T}"] = {s_: {"ratio": c[s_]["ratio"], "calmar": c[s_]["calmar"], "sharpe": c[s_]["sharpe"],
                                                               "hedge_mean_ann": c[s_]["hedge_mean_ann"]} for s_ in c}
    res["neighbourhood"] = nb
    res["neighbourhood_bh_q"] = ST.bh({k: v["IS"]["ratio"]["p_le0"] for k, v in nb.items()})
    # information: BTC weekly return vs v1c on v1c drawdown days
    from ai_trader.research.optw3.common import Ctx3  # noqa: F401
    res["book"] = {"P1": CM.book_test({x: v for x, v in zip(days, prim, strict=True)}, h0), "P2": CM.book_test({x: v for x, v in zip(days, bx, strict=True)}, h0),
                   "P3": CM.book_test({x: v for x, v in zip(days, p3, strict=True)}, h0)}
    res["book_volscaled"] = {"P1": CM.book_test({x: v for x, v in zip(days, prim, strict=True)}, h0, volscale=True)}
    res["coverage"] = coverage({"BTC": t})
    res["v1c_dd_info"] = dd_info(days, b)
    return res


def worst_month(x: np.ndarray, days: np.ndarray) -> float:
    mm: dict = {}
    for v, d in zip(x, days, strict=True):
        mm.setdefault((d.year, d.month), []).append(v)
    return float(min(np.prod(1 + np.array(v)) - 1 for v in mm.values())) if mm else float("nan")


def timing_placebo(h: np.ndarray, y: np.ndarray, actual: float, rng_seed: int = SEED + 9) -> dict:
    rng = np.random.default_rng(rng_seed)
    n = len(h)
    nb = n // 7
    blocks = [h[i * 7:(i + 1) * 7] for i in range(nb)]
    tail = h[nb * 7:]
    base = ratio(y)
    sims = []
    for _ in range(REPS):
        perm = rng.permutation(nb)
        hp = np.concatenate([blocks[i] for i in perm] + [tail])
        sims.append(ratio(y + hp) - base)
    sims = np.array(sims)
    return {"p": float(np.mean(sims >= actual)), "actual": actual, "placebo_mean": float(np.mean(sims))}


def dd_info(days: list[date], b: np.ndarray) -> dict:
    p = pl.read_parquet(CM.OUT / "o10_BTC_bh.parquet").sort("day")
    S = dict(zip(p["day"].to_list(), p["S"].to_list(), strict=True))
    eq = np.cumprod(1 + b)
    ddn = eq / np.maximum.accumulate(eq) - 1 < -0.02
    wk_b, wk_d = {}, {}
    for d, v, f in zip(days, b, ddn, strict=True):
        w = ST.week_of(d)
        wk_b[w] = wk_b.get(w, 0.0) + v
        wk_d[w] = wk_d.get(w, False) or bool(f)
    ws = [w for w in sorted(wk_b) if w in S and (w + timedelta(days=7)) in S and S[w] and S[w + timedelta(days=7)]]
    rb = np.array([S[w + timedelta(days=7)] / S[w] - 1 for w in ws])
    vb = np.array([wk_b[w] for w in ws])
    dd = np.array([wk_d[w] for w in ws])
    return {"corr_all_weeks": float(np.corrcoef(rb, vb)[0, 1]), "corr_dd_weeks": float(np.corrcoef(rb[dd], vb[dd])[0, 1]) if dd.sum() > 10 else None,
            "n_dd_weeks": int(dd.sum()), "btc_mean_ret_dd_weeks": float(rb[dd].mean()) if dd.sum() else None,
            "v1c_worst10_weeks_btc_ret": [float(rb[i]) for i in np.argsort(vb)[:10]]}


# ====================================================================== O7
def a7() -> dict:
    res: dict = {}
    pin = {c: load("o7", c, "pin") for c in COINS}
    days = {c: load("o7", c, "days") for c in COINS}
    mon = {c: load("o7", c, "mon") for c in COINS}

    def pooled(col_f: str, col_t: str, filt=None) -> tuple[np.ndarray, list[date], dict]:
        per: dict = {}
        for c in COINS:
            p = pin[c]
            if col_f not in p.columns:
                continue
            p = p.filter(pl.col(col_f).is_finite() & pl.col(col_t).is_finite())
            if filt is not None:
                p = p.filter(filt)
            for r in p.select("day", col_f, col_t).iter_rows():
                per.setdefault(r[0], []).append(r[1] - r[2])
        ws = sorted(per)
        return np.array([np.mean(per[w]) for w in ws]), ws, per

    x, w, _ = pooled("xf_star", "xt_star")
    st_neg = wstats(-x, w)
    st = wstats(x, w)
    xp, wp, _ = pooled("xf_prime", "xt_prime")
    common = sorted(set(w) & set(wp))
    dmap, pmap = dict(zip(w, x, strict=True)), dict(zip(wp, xp, strict=True))
    dd = np.array([dmap[k] - pmap[k] for k in common])
    rng = np.random.default_rng(SEED + 7)
    out_pl = {}
    for s_, m in seg_mask(common).items():
        v = dd[m]
        if len(v) > 10:
            act = float(v.mean())
            sims = np.array([(v * rng.choice([-1.0, 1.0], len(v))).mean() for _ in range(REPS)])
            out_pl[s_] = {"actual": act, "p": float(np.mean(sims <= act)), "n": len(v)}
    v = ST.verdict(st_neg, out_pl.get("IS", {}).get("p", 1.0) < 0.15)
    res["H-OPTW3-7"] = {"stats_x_diff": st, "stats_sign_reversed": st_neg, "strike_placebo": out_pl, "verdict": v,
                        "per_coin": {c: wstats(*pooled_coin(pin[c], "xf_star", "xt_star")) for c in COINS},
                        "per_year": per_year(x, w),
                        "fri_mean_x": {c: _f(pin[c]["xf_star"].drop_nans().mean()) for c in COINS},
                        "thu_mean_x": {c: _f(pin[c]["xt_star"].drop_nans().mean()) for c in COINS}}
    # 7b monthly dose
    xm, wm, _ = pooled("xf_star", "xt_star", pl.col("monthly"))
    mset = set(wm)
    o7b = {}
    for s_ in ("IS", "HO"):
        a = np.array([v for v, d in zip(x, w, strict=True) if d in mset and ST.seg(d) == s_])
        b = np.array([v for v, d in zip(x, w, strict=True) if d not in mset and ST.seg(d) == s_])
        if len(a) > 2 and len(b) > 2:
            from scipy import stats as sps

            t_, p2 = sps.ttest_ind(a, b, equal_var=False)
            o7b[s_] = {"monthly_mean": float(a.mean()), "other_mean": float(b.mean()), "diff": float(a.mean() - b.mean()), "t": float(t_),
                       "p_one_lower": float(p2 / 2 if t_ < 0 else 1 - p2 / 2), "n_monthly": len(a), "n_other": len(b)}
    v7b = "inconclusive"
    if "IS" in o7b and "HO" in o7b:
        if o7b["IS"]["diff"] < 0 and o7b["IS"]["p_one_lower"] < 0.05 and o7b["HO"]["diff"] < 0:
            v7b = "supports"
        elif o7b["IS"]["diff"] > 0 and o7b["IS"]["p_one_lower"] > 0.95 and o7b["HO"]["diff"] >= 0:
            v7b = "contradicts"
    res["H-OPTW3-7b"] = {"test": o7b, "verdict": {"verdict": v7b, "tier_3a": bool("IS" in o7b and o7b["IS"]["diff"] < 0 and o7b["IS"]["p_one_lower"] < 0.15 and o7b.get("HO", {}).get("diff", 1) < 0)}}
    # 7c / 7d
    for hid, fn in (("H-OPTW3-7c", "supp"), ("H-OPTW3-7d", "rel")):
        per: dict = {}
        for c in COINS:
            dmp = {r["day"]: r for r in days[c].iter_rows(named=True)}
            for fr in pin[c]["day"].to_list():
                q = _vq(dmp.get(fr), fn)
                o = [_vq(dmp.get(fr - timedelta(days=k)), fn) for k in range(1, 7)]
                o = [v for v in o if v is not None and np.isfinite(v)]
                if q is not None and np.isfinite(q) and len(o) >= 4:
                    per.setdefault(fr, []).append(q - float(np.mean(o)))
        ws = sorted(per)
        xx = np.array([np.mean(per[k]) for k in ws])
        if fn == "supp":
            res[hid] = {"stats": wstats(xx, ws), "stats_sign_reversed": wstats(-xx, ws), "verdict": ST.verdict(wstats(-xx, ws))}
        else:
            res[hid] = {"stats": wstats(xx, ws), "verdict": ST.verdict(wstats(xx, ws))}
    # neighbourhood pin variants
    nb = {}
    for nm, (cf, ct) in {"K_maxpain": ("xf_mp", "xt_mp"), "K_round": ("xf_round", "xt_round"), "Kstar_08price": ("xf08_star", "xt08_star")}.items():
        xx, ww, _ = pooled(cf, ct)
        nb[nm] = {"stats": wstats(xx, ww), "stats_sign_reversed": wstats(-xx, ww)}
    # 7m monetisation
    M = pl.concat([mon[c] for c in COINS if mon[c] is not None and mon[c].height], how="diagonal_relaxed")
    cells = {}
    for H in (0, 4):
        for km in ("star", "atm"):
            for hedge in ("BAND10", "none"):
                g = M.filter((pl.col("kind") == "fri") & (pl.col("H") == H) & (pl.col("kmode") == km) & (pl.col("hedge") == hedge))
                cells[f"H{H}_{km}_{hedge}"] = mon_stats(g)
    prim = cells["H0_star_BAND10"]
    v = verdict(prim["tick"]["hier"], None, prim["tick"]["model"])
    thu = mon_stats(M.filter((pl.col("kind") == "thu") & (pl.col("H") == 0) & (pl.col("kmode") == "atm") & (pl.col("hedge") == "BAND10")))
    res["H-OPTW3-7m"] = {"primary": prim, "verdict": v, "thursday_same_rules_atm": thu}
    res["D-OPTW3-7n"] = {"pin_variants": nb, "monetisation_cells": cells,
                         "mon_bh_q": ST.bh({k: v_["tick"]["hier"]["IS"]["p"] for k, v_ in cells.items()})}
    # book: primary 7m stream (tick window) as daily fraction on the Friday
    g = M.filter((pl.col("kind") == "fri") & (pl.col("H") == 0) & (pl.col("kmode") == "star") & (pl.col("hedge") == "BAND10") & (pl.col("expiry") >= CM.TICK0))
    s = g.group_by("expiry").agg(pl.col("net_hier").mean())
    stream = {r[0]: r[1] / 100 for r in s.iter_rows()}
    res["book"] = {"7m": CM.book_test(stream, CM.TICK0)}
    res["book_volscaled"] = {"7m": CM.book_test(stream, CM.TICK0, volscale=True)}
    return res


def pooled_coin(p: pl.DataFrame, cf: str, ct: str):
    p = p.filter(pl.col(cf).is_finite() & pl.col(ct).is_finite())
    return (p[cf] - p[ct]).to_numpy(), p["day"].to_list()


def _vq(r: dict | None, fn: str) -> float | None:
    if r is None:
        return None
    try:
        if fn == "supp":
            base = [r[f"rv{h:02d}"] for h in range(7)]
            if r["n07"] < 50 or min(r[f"n{h:02d}"] for h in range(7)) < 50:
                return None
            med = float(np.median(base))
            return math.log(max(r["rv07"], 1e-12) / max(med, 1e-12))
        if r["n07"] < 50 or r["n08"] < 50:
            return None
        return math.log(max(r["rv08"], 1e-12) / max(r["rv07"], 1e-12))
    except (KeyError, TypeError):
        return None


def mon_stats(g: pl.DataFrame) -> dict:
    out = {}
    for era, f in (("tick", pl.col("expiry") >= CM.TICK0), ("model_era", pl.col("expiry") < CM.TICK0)):
        h = g.filter(f)
        out[era] = {}
        for m in ("hier", "model", "model14"):
            s = h.group_by("expiry").agg(pl.col(f"net_{m}").mean()).sort("expiry")
            out[era][m] = wstats(s[f"net_{m}"].to_numpy(), s["expiry"].to_list()) if s.height else {}
        if h.height:
            s = h.group_by("expiry").agg(pl.col("gross_mid").mean() / CM.CAP * 100).sort("expiry")
            out[era]["gross_mid"] = wstats(s["gross_mid"].to_numpy(), s["expiry"].to_list())
            out[era]["print_both_share"] = float((h["kinds"] == "pp").mean())
    return out


# ====================================================================== O8
def a8() -> dict:
    import pandas as pd

    from ai_trader.research.volmon import book as VB

    res: dict = {}
    T = pl.concat([load("o8", c, "trades") for c in COINS], how="diagonal_relaxed")
    Dl = pl.concat([load("o8", c, "daily") for c in COINS])
    W, V, meta, Bx = VB.load()
    kinds = Bx.kind_of(meta)
    IS0, CUT, END8 = pd.Timestamp("2021-07-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-20")
    grid = pd.DatetimeIndex(W.index)
    cols = {"BTC": "WS16|spec_a|BTCUSDT", "ETH": "WS16|spec_a|ETHUSDT"}
    base_v1c = VB.v1c(V, W, "v1b")
    # per trade x (cell, sidek) daily arrays on the W grid
    gi = {d.date().toordinal(): i for i, d in enumerate(grid)}
    ntr = {c: int(T.filter((pl.col("coin") == c) & (pl.col("cell") == "PERP"))["trade"].max()) + 1 for c in COINS}

    _cache: dict = {}

    def arr(c: str, cell: str, sidek: str, col: str = "r_hier") -> np.ndarray:
        if (c, cell, sidek, col) in _cache:
            return _cache[(c, cell, sidek, col)]
        A = np.zeros((ntr[c], len(grid)))
        _cache[(c, cell, sidek, col)] = A
        g = Dl.filter((pl.col("coin") == c) & (pl.col("cell") == cell) & (pl.col("sidek") == sidek))
        for tr_, dd, v in g.select("trade", "dord", col).iter_rows():
            j = gi.get(dd)
            if j is not None:
                A[tr_, j] += v
        return A

    def have(c: str, cell: str, sidek: str) -> np.ndarray:
        if ("have", c, cell, sidek) in _cache:
            return _cache[("have", c, cell, sidek)]
        ok = np.zeros(ntr[c], bool)
        _cache[("have", c, cell, sidek)] = ok
        g = T.filter((pl.col("coin") == c) & (pl.col("cell") == cell) & (pl.col("sidek") == sidek) & (~pl.col("missing").fill_null(True)))
        ok[g["trade"].to_numpy()] = True
        return ok

    P = {c: {s: arr(c, "PERP", s) for s in ("act", "flip")} for c in COINS}
    first_day = {c: W[cols[c]].first_valid_index() for c in COINS}

    def compose(streams: dict) -> pd.Series:
        W2 = W.copy()
        for c, x in streams.items():
            sr = pd.Series(x, index=grid)
            sr[sr.index < first_day[c]] = np.nan
            W2[cols[c]] = sr
        V2 = Bx.vol_scale(W2, kinds)
        return VB.v1c(V2, W2, "v1b")

    def cell_books(cell: str, mode_col: str = "r_hier", sides: dict | None = None) -> tuple[pd.Series, pd.Series, dict]:
        so, sp, info = {}, {}, {}
        for c in COINS:
            O = {s: arr(c, cell, s, mode_col) for s in ("act", "flip")}
            ok = {s: have(c, cell, s) for s in ("act", "flip")}
            sd = np.ones(ntr[c], bool) if sides is None else sides[c]       # True = actual side
            pick_o = np.where(sd[:, None], np.where(ok["act"][:, None], O["act"], P[c]["act"]), np.where(ok["flip"][:, None], O["flip"], P[c]["flip"]))
            pick_p = np.where(sd[:, None], P[c]["act"], P[c]["flip"])
            so[c], sp[c] = pick_o.sum(0), pick_p.sum(0)
            info[c] = {"trades": ntr[c], "option_trades": int(ok["act"].sum())}
        return compose(so), compose(sp), info

    def cmp(a: pd.Series, b: pd.Series) -> dict:
        out = VB.seg_compare(a, b, IS0, CUT, END8)
        for s_, (lo, hi) in (("llm_in_sample", (IS0, CUT - pd.Timedelta(days=1))), ("clean_holdout", (CUT, END8))):
            x, y = a.loc[lo:hi].to_numpy(), b.loc[lo:hi].to_numpy()
            idx = Z.sb_indices(len(x), REPS, 10.0, SEED)
            out[s_]["es5_diff"] = Z.paired(x, y, Z.es, idx)
        return out

    opt_b, perp_b, info = cell_books("S25_28")
    rc = float((perp_b - base_v1c).loc[IS0:END8].abs().max())
    prim = cmp(opt_b, perp_b)
    res["reconcile_perp_rewalk_vs_official_v1c_maxabs"] = rc
    res["corr_perp_rewalk_vs_official_v1c"] = float(np.corrcoef(perp_b.loc[IS0:END8], base_v1c.loc[IS0:END8])[0, 1])
    opt_m, _, _ = cell_books("S25_28", "r_model")
    prim_m = cmp(opt_m, perp_b)
    # placebo: random sides in both instruments
    rng = np.random.default_rng(SEED + 8)
    act_d = prim["llm_in_sample"]["diff"]["diff"]
    sims = []
    nrep = REPS
    for _ in range(nrep):
        sides = {c: rng.random(ntr[c]) < 0.5 for c in COINS}
        a, b, _ = cell_books("S25_28", sides=sides)
        x, y = a.loc[IS0:CUT - pd.Timedelta(days=1)].to_numpy(), b.loc[IS0:CUT - pd.Timedelta(days=1)].to_numpy()
        sims.append(Z.sharpe(x) - Z.sharpe(y))
    sims = np.array(sims)
    plac = {"p": float(np.mean(sims >= act_d)), "actual": act_d, "placebo_mean": float(sims.mean()), "reps": nrep}
    v = book_rule(prim["llm_in_sample"]["diff"], prim["clean_holdout"]["diff"])
    if v["verdict"] == "supports" or v["tier_3a"]:
        if not (plac["p"] < 0.15 and prim_m["llm_in_sample"]["diff"]["diff"] > 0):
            v = {"verdict": "inconclusive", "tier_3a": False, "gate_fail": True}
    res["H-OPTW3-8"] = {"book": prim, "book_all_model": prim_m, "placebo": plac, "verdict": v, "info": info}
    # trade level (8b) and tails (8c)
    tl = trade_level(T, "S25_28")
    res["H-OPTW3-8b"] = tl
    res["H-OPTW3-8c"] = tails(T, "S25_28", prim)
    nb = {}
    for struct in ("S25", "S40_15", "ATM"):
        for md in (14, 28, 56):
            cell = f"{struct}_{md}"
            a, b, _ = cell_books(cell)
            c_ = VB.seg_compare(a, b, IS0, CUT, END8)
            nb[cell] = {"book_sharpe_diff": {s_: c_[s_]["diff"] for s_ in c_}, "sharpe_opt": {s_: c_[s_]["alt"].get("sharpe") for s_ in c_},
                        "sharpe_perp": {s_: c_[s_]["base"].get("sharpe") for s_ in c_}, "maxdd": {s_: (c_[s_]["alt"].get("max_dd"), c_[s_]["base"].get("max_dd")) for s_ in c_},
                        "trade": trade_level(T, cell)["stats"]}
    res["D-OPTW3-8n"] = nb
    res["D-OPTW3-8n_bh_q"] = ST.bh({k: v_["book_sharpe_diff"]["llm_in_sample"]["p_le0"] for k, v_ in nb.items()})
    g = T.filter((pl.col("cell") == "S25_28") & (pl.col("sidek") == "act") & (~pl.col("missing").fill_null(True)))
    res["coverage"] = {"option_trades": g.height, "print_fill_share": float(g["n_print"].sum() / max(g["n_leg_fills"].sum(), 1)),
                       "rolls": int(g["n_roll"].sum()), "aborted_rolls": int(g["aborted_roll"].sum())}
    res["stand_alone"] = {"opt_stream_sharpe_IS": None}
    return res


def trade_level(T: pl.DataFrame, cell: str) -> dict:
    o = T.filter((pl.col("cell") == cell) & (pl.col("sidek") == "act") & (~pl.col("missing").fill_null(True))).select("coin", "trade", "entry_ms", "R_hier", "R_model")
    p = T.filter(pl.col("cell") == "PERP").select("coin", "trade", pl.col("R_hier").alias("R_perp"))
    j = o.join(p, on=["coin", "trade"]).with_columns(
        pl.from_epoch("entry_ms", time_unit="ms").dt.date().alias("ed"), (pl.col("R_hier") - pl.col("R_perp")).alias("d"),
        (pl.col("R_model") - pl.col("R_perp")).alias("dm"))
    out = {}
    for s_ in ("IS", "HO"):
        g = j.filter((pl.col("ed") < CM.CUT) if s_ == "IS" else (pl.col("ed") >= CM.CUT))
        out[s_] = clustered(g, "d")
        out[s_]["mean_R_opt"] = _f(g["R_hier"].mean())
        out[s_]["mean_R_perp"] = _f(g["R_perp"].mean())
        out[s_]["all_model_mean_diff"] = _f(g["dm"].mean())
    st = {s_: {"n": out[s_].get("n"), "mean": out[s_].get("mean"), "t": out[s_].get("t"), "p": ST.p_one(out[s_]["t"]) if out[s_].get("t") is not None else None,
               "p_neg": ST.p_one(out[s_]["t"], "lt") if out[s_].get("t") is not None else None} for s_ in out}
    v = ST.verdict(st) if all(st[s_].get("t") is not None for s_ in st) else {"verdict": "inconclusive", "tier_3a": False}
    return {"stats": st, "detail": out, "verdict": v}


def clustered(g: pl.DataFrame, col: str) -> dict:
    n = g.height
    if n < 5:
        return {"n": n}
    m = float(g[col].mean())
    u = g.with_columns(((pl.col("ed").cast(pl.Date) - pl.duration(days=0)).dt.truncate("1w")).alias("wk"), (pl.col(col) - m).alias("u")).group_by("wk").agg(pl.col("u").sum())["u"].to_numpy()
    G = len(u)
    se = float(np.sqrt((u @ u) * G / max(G - 1, 1)) / n)
    return {"n": n, "weeks": G, "mean": m, "t": m / se if se > 0 else None, "median": float(g[col].median())}


def tails(T: pl.DataFrame, cell: str, prim: dict) -> dict:
    o = T.filter((pl.col("cell") == cell) & (pl.col("sidek") == "act") & (~pl.col("missing").fill_null(True))).select("coin", "trade", "entry_ms", "R_hier")
    p = T.filter(pl.col("cell") == "PERP").select("coin", "trade", pl.col("R_hier").alias("R_perp"))
    j = o.join(p, on=["coin", "trade"]).with_columns(pl.from_epoch("entry_ms", time_unit="ms").dt.date().alias("ed"))
    rng = np.random.default_rng(SEED + 10)

    def cvar(v, q=0.10):
        k = max(int(math.ceil(q * len(v))), 1)
        return float(np.sort(v)[:k].mean())

    out = {}
    for s_ in ("IS", "HO"):
        g = j.filter((pl.col("ed") < CM.CUT) if s_ == "IS" else (pl.col("ed") >= CM.CUT))
        a, b = g["R_hier"].to_numpy(), g["R_perp"].to_numpy()
        if len(a) < 5:
            out[s_] = {"n": len(a)}
            continue
        d0 = cvar(a) - cvar(b)
        ds = []
        for _ in range(REPS):
            ix = rng.integers(0, len(a), len(a))
            ds.append(cvar(a[ix]) - cvar(b[ix]))
        ds = np.array(ds)
        out[s_] = {"n": len(a), "cvar10_opt": cvar(a), "cvar10_perp": cvar(b), "diff": d0, "p_le0": float(np.mean(ds <= 0)), "p_ge0": float(np.mean(ds >= 0)),
                   "worst_opt": float(a.min()), "worst_perp": float(b.min())}
    book_es = {s_: prim[k]["es5_diff"] for s_, k in (("IS", "llm_in_sample"), ("HO", "clean_holdout"))}
    sup = all(k in out and "diff" in out[k] for k in ("IS", "HO")) and out["IS"]["diff"] > 0 and out["IS"]["p_le0"] < 0.05 and out["HO"]["diff"] > 0 and \
        book_es["IS"]["diff"] > 0 and book_es["IS"]["p_le0"] < 0.05 and book_es["HO"]["diff"] > 0
    t3a = all(k in out and "diff" in out[k] for k in ("IS", "HO")) and out["IS"]["diff"] > 0 and out["IS"]["p_le0"] < 0.15 and out["HO"]["diff"] > 0 and \
        book_es["IS"]["diff"] > 0 and book_es["IS"]["p_le0"] < 0.15 and book_es["HO"]["diff"] > 0
    con = "IS" in out and "diff" in out["IS"] and out["IS"]["diff"] < 0 and out["IS"]["p_ge0"] < 0.05 and book_es["IS"]["diff"] < 0
    return {"trade_cvar10": out, "book_es5": book_es, "verdict": {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "tier_3a": bool(t3a or sup)}}


# ====================================================================== ranking
def rank() -> dict:
    rows = []
    for blk in ("o4", "o7", "o9", "o10"):
        p = CM.OUT / f"results_{blk}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        for name, bt in r.get("book", {}).items():
            if not isinstance(bt, dict) or "IS" not in bt:
                continue
            rows.append({"block": blk, "stream": name, "wf_dSharpe_IS": bt["IS"]["wf"]["delta"], "wf_p_IS": bt["IS"]["wf"]["p_le0"],
                         "wf_dSharpe_HO": bt.get("HO", {}).get("wf", {}).get("delta"), "static_dSharpe_IS": bt["IS"]["static"]["delta"],
                         "static_p_IS": bt["IS"]["static"]["p_le0"], "static_dSharpe_HO": bt.get("HO", {}).get("static", {}).get("delta"),
                         "corr": bt.get("corr"), "corr_dd_days": bt.get("corr_dd_days"), "corr_lower_tail": bt.get("corr_lower_tail"),
                         "stream_ann_ret": bt.get("stream_ann_ret"), "gates": bt.get("gates")})
    p8 = CM.OUT / "results_o8.json"
    if p8.exists():
        r = json.loads(p8.read_text(encoding="utf-8"))
        b = r["H-OPTW3-8"]["book"]
        rows.append({"block": "o8", "stream": "S25_28 replacement (not additive)", "wf_dSharpe_IS": None, "static_dSharpe_IS": b["llm_in_sample"]["diff"]["diff"],
                     "static_p_IS": b["llm_in_sample"]["diff"]["p_le0"], "static_dSharpe_HO": b["clean_holdout"]["diff"]["diff"],
                     "corr": b["llm_in_sample"]["corr"], "note": "Sharpe(v1c with option-spread BTC/ETH trend) - Sharpe(v1c with perp A0); corr = between the two books"})
    key = lambda x: (-(x["wf_dSharpe_IS"] if x["wf_dSharpe_IS"] is not None else -9), -(x["static_dSharpe_IS"] or -9),
                     (x.get("corr_dd_days") if x.get("corr_dd_days") is not None else 9))
    rows.sort(key=key)
    return {"ranking": rows}


if __name__ == "__main__":
    blocks = sys.argv[1:] or ["o4", "o7", "o8", "o9", "o10", "bk"]
    fn = {"o4": a4, "o7": a7, "o8": a8, "o9": a9, "o10": a10}
    for b_ in blocks:
        if b_ == "bk":
            dump("bk", rank())
        else:
            dump(b_, fn[b_]())
        print("done", b_, flush=True)
    _ = UTC


# ====================================================================== O7 post-hoc diagnostic (EXPLORATORY, written after the H-OPTW3-7 result)
def o7_posthoc() -> dict:
    """Friday-only diffusion null (post hoc): does the 08:00 price end closer to K than a driftless Gaussian move with the
    REALISED 00:00-08:00 variance (Binance 1m) predicts? excess = (|ln S08/K| - E|a + s Z|) / s, a = ln S00/K. Not registered;
    motivated by the look-ahead found in the Thursday control (K* uses volume up to Friday 00:00, i.e. Thursday's trading)."""
    from scipy.stats import norm

    out = {}
    for c in COINS:
        pin = load("o7", c, "pin").filter(pl.col("Kstar").is_not_null())
        dmp = {r["day"]: r for r in load("o7", c, "days").iter_rows(named=True)}
        for kn in ("Kstar", "Kprime", "Kround", "Kmp"):
            ex, days = [], []
            for r in pin.iter_rows(named=True):
                dr = dmp.get(r["day"])
                K = r[kn]
                if dr is None or K is None or not np.isfinite(K) or min(dr[f"n{h:02d}"] for h in range(8)) < 50:
                    continue
                s = math.sqrt(sum(dr[f"rv{h:02d}"] for h in range(8)))
                if not (s > 0 and r["S00_f"] and r["S08_f"]):
                    continue
                a = math.log(r["S00_f"] / K)
                e = s * math.sqrt(2 / math.pi) * math.exp(-a * a / (2 * s * s)) + a * (1 - 2 * norm.cdf(-a / s))
                ex.append((abs(math.log(r["S08_f"] / K)) - e) / s)
                days.append(r["day"])
            out[f"{c}_{kn}"] = wstats(np.array(ex), days)
    return out
