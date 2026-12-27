"""CASCLONG event study (block CASCLONG): events with 24 h forward returns, the matched random-long null, shifted-event
placebos, per-asset / per-year tables, the market-relative and disjoint-day versions, and the payer measurements.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name ccl_s -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.casclong.study build      # -> data/research/casclong/ev_*.parquet
    ... -m ai_trader.research.casclong.study analyse                                       # -> data/research/casclong/study.json

Event sets (block CASCLONG): S0 Bybit L20 DEF-P (the PAYSCAN set; contaminated), S1 Binance non-L20 DEF-P (primary),
S2 Binance L20 DEF-P, S3 Bybit non-L20 DEF-P (altwk, 2024-12..), S4 Binance non-L20 DEF-N, S5 Binance non-L20 DEF-R.
z_long = ln(P_exit / P_entry) / (sigma4_t x sqrt(6)); entry = the close t (DEF-P / R) or the price at t + 15 min (DEF-N);
exit = the close t + 24 h. Key of the null = (symbol, segment, close hour, own-vol tercile).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl

from ai_trader.research.casclong import common as C
from ai_trader.research.casclong import data as D

OUT = D.OUT
H, DAY, BAR, CUT_MS = D.H, D.DAY, D.BAR, D.CUT_MS
HB = 6                            # 24 h in 4h bars
SHIFT = 42                        # 7 days in 4h bars (placebo)
BETA_WIN = 540                    # 90 days of 4h bars
SETS = {"S0": ("l20", "P", None), "S1": ("bn", "P", False), "S2": ("bn", "P", True), "S3": ("by", "P", False),
        "S4": ("bn", "N", False), "S5": ("bn", "R", False)}
CASCADE_FEAT = D.ROOT / "data" / "research" / "cascade" / "feat"
FUNDR_FRAMES = D.ROOT / "data" / "research" / "fundr" / "frames"
FUNDR_FEAT = D.ROOT / "data" / "research" / "fundr" / "feat"
MODX = D.ROOT / "data" / "research" / "modx" / "stage3b" / "use"


# ------------------------------------------------------------------------------------------------ per-symbol arrays
def l20_panel(sym: str) -> pl.DataFrame:
    """S0 panel from the exact PAYSCAN inputs: cascade feat (z_bar, r_bar, pct_doi_90), fundr frames sigma4, MODX close."""
    f = pl.read_parquet(CASCADE_FEAT / f"{sym}.parquet").select("close_ms", "z_bar", "r_bar", "pct_doi_90", "oi")
    sg = pl.read_parquet(FUNDR_FRAMES / f"{sym}.parquet").select("close_ms", "sigma4", "close")
    g = pl.read_parquet(FUNDR_FEAT / f"{sym}.parquet").select("close_ms", "last")
    p = f.join(sg, on="close_ms", how="left").join(g, on="close_ms", how="left").sort("close_ms")
    return p.rename({"close": "c", "pct_doi_90": "pct_doiP_90"})


def tercile(t: np.ndarray, sig: np.ndarray) -> np.ndarray:
    from ai_trader.research.fundr.data import trailing_pct

    pc = trailing_pct(t, sig, 180)
    return np.where(np.isfinite(pc), np.where(pc < 1 / 3, 0, np.where(pc > 2 / 3, 2, 1)), -1)


def btc_logc(venue: str) -> dict[int, float]:
    p = pl.read_parquet(OUT / ("bn4h" if venue == "bn" else "by4h") / "BTCUSDT.parquet").select("close_ms", "c")
    return dict(zip(p["close_ms"].to_list(), np.log(p["c"].to_numpy()).tolist()))


def sym_arrays(sid: str, sym: str, btc: dict[int, float] | None) -> dict | None:
    venue, dfn, _ = SETS[sid]
    if venue == "l20":
        p = l20_panel(sym)
        t = p["close_ms"].to_numpy().astype(np.int64)
        z = p["z_bar"].to_numpy()
        pc = p["pct_doiP_90"].to_numpy()
        ev = (pc <= D.Q) & (np.abs(z) >= D.K)
        d = np.sign(z)
        rb = p["r_bar"].to_numpy()
        # PAYSCAN: forward = sum of the next 6 r_bar (all finite, consecutive bars); cumulative log close from r_bar
        lc = np.r_[0.0, np.cumsum(np.nan_to_num(rb[1:]))]
        entry_lc, exit_lc = lc.copy(), lc.copy()
        okr = np.isfinite(rb)
        sig = p["sigma4"].to_numpy()
        liq = np.ones(len(t), bool)
        extra = {"fund_last": p["last"].to_numpy(), "imb4": np.full(len(t), np.nan), "qv4": np.full(len(t), np.nan),
                 "oiN": np.full(len(t), np.nan), "qvd30": np.full(len(t), np.inf), "c": p["c"].to_numpy()}
    else:
        f = OUT / f"{venue}4h" / f"{sym}.parquet"
        if not f.exists():
            return None
        p = pl.read_parquet(f)
        t = p["close_ms"].to_numpy().astype(np.int64)
        ev, d = D.flags(p, dfn)
        c = p["c"].to_numpy()
        okr = np.isfinite(c)
        lc = np.log(c)
        entry_lc = np.log(p["p15"].to_numpy()) if dfn == "N" else lc
        exit_lc = lc
        sig = p["sigma4"].to_numpy()
        liq = D.liquid(p, venue)
        extra = {"imb4": p["imb4"].to_numpy(), "qv4": p["qv4"].to_numpy(), "oiN": p["oiN"].to_numpy(), "qvd30": p["qvd30"].to_numpy(), "c": c}
    n = len(t)
    if n < 2 * HB + 10:
        return None
    ok_win = np.zeros(n, bool)
    idx = np.arange(n - HB)
    cons = (t[idx + HB] - t[idx]) == HB * BAR
    fin = np.isfinite(entry_lc[idx]) & np.isfinite(exit_lc[idx + HB]) & np.isfinite(sig[idx]) & (sig[idx] > 0)
    if venue == "l20":   # every bar of the window finite (PAYSCAN rule)
        cs = np.r_[0, np.cumsum(~okr)]
        fin &= (cs[idx + HB + 1] - cs[idx + 1]) == 0
    ok_win[idx] = cons & fin
    fwd = np.full(n, np.nan)
    fwd[idx] = exit_lc[idx + HB] - entry_lc[idx]
    z = fwd / (sig * math.sqrt(HB))
    simple = np.expm1(fwd)
    # market-relative (beta to BTC on the same venue; trailing 90 days of 4h log returns, strictly before t)
    zrel = np.full(n, np.nan)
    if btc is not None and sym != "BTCUSDT":
        bl = np.array([btc.get(int(x), np.nan) for x in t])
        rb_ = np.r_[np.nan, np.diff(bl)]
        rc_ = np.r_[np.nan, np.diff(lc)]
        s = pl.DataFrame({"x": rb_, "y": rc_}).with_columns(pl.col("x").fill_nan(None), pl.col("y").fill_nan(None))
        cov = s.select(pl.rolling_cov("x", "y", window_size=BETA_WIN, min_samples=180)).to_series().shift(1)
        var = s["x"].rolling_var(BETA_WIN, min_samples=180).shift(1)
        beta = (cov / var).fill_nan(None).fill_null(float("nan")).to_numpy().astype(float)
        bf = np.full(n, np.nan)
        bf[idx] = bl[idx + HB] - bl[idx]
        zrel = (fwd - beta * bf) / (sig * math.sqrt(HB))
    vt = tercile(t, sig)
    seg = (t >= CUT_MS).astype(np.int8)
    slot = ((t // H) % 24).astype(np.int8)
    evm = ev & liq & ok_win
    # post-event flow (Binance) and OI change over (t, t + 24 h]
    imb_post = np.full(n, np.nan)
    doi_post = np.full(n, np.nan)
    qv, im, oi = extra["qv4"], extra["imb4"], extra["oiN"]
    if np.isfinite(im).any():
        bq = (im * qv + qv) / 2
        cq = np.r_[0.0, np.cumsum(np.nan_to_num(qv))]
        cb = np.r_[0.0, np.cumsum(np.nan_to_num(bq))]
        sq = cq[idx + HB + 1] - cq[idx + 1]
        sb = cb[idx + HB + 1] - cb[idx + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            imb_post[idx] = np.where(sq > 0, (2 * sb - sq) / sq, np.nan)
            doi_post[idx] = np.log(oi[idx + HB]) - np.log(oi[idx])
    return {"t": t, "ev": evm, "dir": d, "z": z, "simple": simple, "zrel": zrel, "sig": sig, "vt": vt, "seg": seg, "slot": slot,
            "ok": ok_win & liq & (vt >= 0), "imb4": im, "imb_post": imb_post, "doi_post": doi_post, "qvd30": extra["qvd30"],
            "fund_last": extra.get("fund_last"), "c": extra["c"], "entry_lc": entry_lc}


def symbols(sid: str) -> list[str]:
    venue, _, l20 = SETS[sid]
    if venue == "l20":
        return list(D.L20)
    syms = D.bn_symbols() if venue == "bn" else D.by_symbols()
    return [s for s in syms if (s in D.L20) == bool(l20)]


def build(sid: str) -> None:
    venue = SETS[sid][0]
    btc = btc_logc(venue) if venue in ("bn", "by") else None
    evs, pools = [], []
    for s in symbols(sid):
        a = sym_arrays(sid, s, btc)
        if a is None:
            continue
        n = len(a["t"])
        ei = np.where(a["ev"] & (a["vt"] >= 0))[0]
        near = np.zeros(n, bool)
        for i in np.where(a["ev"])[0]:
            near[max(0, i - HB):i + HB + 1] = True
        pi = np.where(a["ok"] & ~near)[0]
        if len(ei):
            row = {"sym": [s] * len(ei), "i": ei, "close_ms": a["t"][ei], "dir": a["dir"][ei].astype(np.int8), "z": a["z"][ei], "simple": a["simple"][ei],
                   "zrel": a["zrel"][ei], "sigma4": a["sig"][ei], "vt": a["vt"][ei], "seg": a["seg"][ei], "slot": a["slot"][ei],
                   "imb4": a["imb4"][ei], "imb_post": a["imb_post"][ei], "doi_post": a["doi_post"][ei], "qvd30": a["qvd30"][ei]}
            for sh, nm in ((SHIFT, "p"), (-SHIFT, "m")):
                j = ei + sh
                okj = (j >= 0) & (j < n)
                jj = np.clip(j, 0, n - 1)
                valid = okj & a["ok"][jj]
                row[f"z_{nm}"] = np.where(valid, a["z"][jj], np.nan)
                row[f"vt_{nm}"] = np.where(valid, a["vt"][jj], -1)
                row[f"seg_{nm}"] = np.where(valid, a["seg"][jj], -1)
                row[f"slot_{nm}"] = np.where(valid, a["slot"][jj], -1)
            evs.append(pl.DataFrame(row))
        if len(pi) == 0:
            continue
        pools.append(pl.DataFrame({"sym": [s] * len(pi), "close_ms": a["t"][pi], "z": a["z"][pi], "zrel": a["zrel"][pi], "vt": a["vt"][pi].astype(np.int8),
                                   "seg": a["seg"][pi], "slot": a["slot"][pi], "imb_post": a["imb_post"][pi], "doi_post": a["doi_post"][pi]}))
    pl.concat(evs, how="vertical_relaxed").write_parquet(OUT / f"ev_{sid}.parquet")
    pl.concat(pools, how="vertical_relaxed").write_parquet(OUT / f"pool_{sid}.parquet")
    print(sid, sum(e.height for e in evs), sum(p.height for p in pools), flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def keys(df: pl.DataFrame, sfx: str = "") -> np.ndarray:
    k = df.select((pl.col("sym") + "|" + pl.col(f"seg{sfx}").cast(pl.Utf8) + "|" + pl.col(f"slot{sfx}").cast(pl.Utf8) + "|"
                   + pl.col(f"vt{sfx}").cast(pl.Utf8)).alias("k"))["k"]
    return k.to_numpy()


def excess_block(e: pl.DataFrame, pool: pl.DataFrame, col: str = "z", seed: int = C.SEED, reps: int = C.REPS) -> dict:
    """Event mean, matched-null expectation, excess with day-cluster t, and the permutation p of the replicate means."""
    if e.height == 0:
        return {"n": 0}
    pv = pool[col].to_numpy()
    okp = np.isfinite(pv)
    ek = keys(e)
    ev = e[col].to_numpy()
    oke = np.isfinite(ev)
    nd = C.null_draws(ek[oke], keys(pool)[okp], pv[okp], reps=reps, seed=seed)
    x = ev[oke][nd["keep"]]
    ex = x - nd["exp"][nd["keep"]]
    day = (e["close_ms"].to_numpy()[oke][nd["keep"]] // DAY)
    obs = float(x.mean()) if len(x) else float("nan")
    cm = C.cluster_mean(ex, day)
    return {"n": int(len(x)), "days": int(len(np.unique(day))), "event_mean": obs, "null_mean": float(np.mean(nd["exp"][nd["keep"]])) if len(x) else None,
            "null_rep_sd": float(nd["rep_means"].std()), "perm_p": C.perm_p(obs, nd["rep_means"]) if len(x) else None,
            "excess": cm, "event_raw": C.cluster_mean(x, day), "t_loc_excess": C.t_location(ex),
            "dropped_no_pool": int((~nd["keep"]).sum())}


def placebo_block(e: pl.DataFrame, pool: pl.DataFrame, nm: str) -> dict:
    pe = e.filter(pl.col(f"seg_{nm}") >= 0).select("sym", "close_ms", pl.col(f"z_{nm}").alias("z"), pl.col(f"seg_{nm}").alias("seg"),
                                                    pl.col(f"slot_{nm}").alias("slot"), pl.col(f"vt_{nm}").alias("vt"))
    return excess_block(pe, pool, "z", seed=C.SEED + 7)


def analyse_set(sid: str, light: bool = False) -> dict:
    e = pl.read_parquet(OUT / f"ev_{sid}.parquet")
    pool = pl.read_parquet(OUT / f"pool_{sid}.parquet")
    out: dict = {"set": sid, "events_total": e.height}
    for seg, sv in (("IS", 0), ("HO", 1)):
        es = e.filter(pl.col("seg") == sv)
        o = {"all": excess_block(es, pool), "flush": excess_block(es.filter(pl.col("dir") < 0), pool),
             "squeeze": excess_block(es.filter(pl.col("dir") > 0), pool)}
        if not light:
            o["rel"] = excess_block(es, pool, "zrel") if np.isfinite(es["zrel"].to_numpy()).any() else {"n": 0}
            o["placebo_p42"] = placebo_block(es, pool, "p")
            o["placebo_m42"] = placebo_block(es, pool, "m")
            o["unconditional_long"] = C.cluster_mean(pool.filter(pl.col("seg") == sv)["z"].to_numpy(),
                                                     pool.filter(pl.col("seg") == sv)["close_ms"].to_numpy() // DAY)
            # per asset (excess vs the asset's own matched pool expectation)
            o["per_asset"] = per_asset(es, pool)
            o["per_year"] = per_year(es, pool)
            o["simple_bp"] = float(es["simple"].mean() * 1e4) if es.height else None
        out[seg] = o
    return out


def per_asset(e: pl.DataFrame, pool: pl.DataFrame) -> dict:
    if e.height == 0:
        return {}
    pv = pool["z"].to_numpy()
    okp = np.isfinite(pv)
    pk = keys(pool)[okp]
    ek = keys(e)
    nd = C.null_draws(ek, pk, pv[okp], reps=1)
    ex = e["z"].to_numpy() - nd["exp"]
    d = pl.DataFrame({"sym": e["sym"], "ex": ex, "keep": nd["keep"]}).filter(pl.col("keep"))
    g = d.group_by("sym").agg(pl.col("ex").mean().alias("m"), pl.len().alias("n")).filter(pl.col("n") >= 5)
    from scipy.stats import binomtest

    pos = int((g["m"] > 0).sum())
    return {"assets_ge5": g.height, "positive": pos, "share_pos": pos / max(1, g.height),
            "sign_p_gt": float(binomtest(pos, g.height, 0.5, alternative="greater").pvalue) if g.height else None,
            "by_asset": {r["sym"]: [round(r["m"], 4), r["n"]] for r in g.sort("n", descending=True).head(40).to_dicts()}}


def per_year(e: pl.DataFrame, pool: pl.DataFrame) -> dict:
    if e.height == 0:
        return {}
    pv = pool["z"].to_numpy()
    okp = np.isfinite(pv)
    nd = C.null_draws(keys(e), keys(pool)[okp], pv[okp], reps=1)
    d = pl.DataFrame({"y": pl.from_epoch(e["close_ms"], time_unit="ms").dt.year(), "ex": e["z"].to_numpy() - nd["exp"], "z": e["z"],
                      "keep": nd["keep"]}).filter(pl.col("keep"))
    g = d.group_by("y").agg(pl.col("ex").mean(), pl.col("z").mean(), pl.len().alias("n")).sort("y")
    return {str(r["y"]): {"excess": round(r["ex"], 4), "z": round(r["z"], 4), "n": r["n"]} for r in g.to_dicts()}


def disjoint(e1: pl.DataFrame, e0: pl.DataFrame) -> pl.DataFrame:
    """S1 events whose close is not within +-24 h of any S0 event close (any L20 coin)."""
    t0 = np.unique(e0["close_ms"].to_numpy())
    t = e1["close_ms"].to_numpy()
    j = np.searchsorted(t0, t)
    lo = np.abs(t - t0[np.clip(j - 1, 0, len(t0) - 1)])
    hi = np.abs(t0[np.clip(j, 0, len(t0) - 1)] - t)
    return e1.filter(pl.Series(np.minimum(lo, hi) > 24 * H))


def payer(e: pl.DataFrame, pool: pl.DataFrame) -> dict:
    """P1: among flushes, z_long on event-bar net taker SELLING share (-imb4), day clusters. P2: among squeezes, post-event
    24 h net taker flow and OI change minus their matched-null expectations. Plus descriptive tables."""
    out = {}
    for seg, sv in (("IS", 0), ("HO", 1)):
        es = e.filter(pl.col("seg") == sv)
        fl, sq = es.filter(pl.col("dir") < 0), es.filter(pl.col("dir") > 0)
        o = {}
        x = -fl["imb4"].to_numpy()
        sd = np.nanstd(x)
        o["P1"] = C.cluster_ols(fl["z"].to_numpy(), (x - np.nanmean(x)) / sd if sd > 0 else x, fl["close_ms"].to_numpy() // DAY)
        o["P1_sd_sellshare"] = float(sd)
        for nm, col, sign in (("imb_post", "imb_post", 1.0), ("doi_post", "doi_post", -1.0)):
            for lab, sub in (("squeeze", sq), ("flush", fl)):
                b = excess_block(sub, pool, col, reps=200)
                o[f"{lab}_{nm}"] = b
        o["desc"] = {lab: {"n": sub.height, "imb4_mean": float(np.nanmean(sub["imb4"].to_numpy())) if sub.height else None,
                           "imb_post_mean": float(np.nanmean(sub["imb_post"].to_numpy())) if sub.height else None,
                           "doi_post_mean": float(np.nanmean(sub["doi_post"].to_numpy())) if sub.height else None}
                     for lab, sub in (("flush", fl), ("squeeze", sq))}
        ps = pool.filter(pl.col("seg") == sv)
        o["desc"]["pool"] = {"imb_post_mean": float(np.nanmean(ps["imb_post"].to_numpy())), "doi_post_mean": float(np.nanmean(ps["doi_post"].to_numpy()))}
        # forced-flow terciles (event-bar net taker selling share among flushes): z_long by tercile
        if fl.height >= 30:
            q = np.nanquantile(x, [1 / 3, 2 / 3])
            terc = np.digitize(x, q)
            o["P1_terciles"] = {str(k): {"n": int((terc == k).sum()), "z": float(np.nanmean(fl["z"].to_numpy()[terc == k]))} for k in range(3)}
        out[seg] = o
    return out


def analyse() -> dict:
    res = {"sets": {}}
    for sid in SETS:
        if (OUT / f"ev_{sid}.parquet").exists():
            res["sets"][sid] = analyse_set(sid)
            print(sid, "done", flush=True)
    e0 = pl.read_parquet(OUT / "ev_S0.parquet")
    e1 = pl.read_parquet(OUT / "ev_S1.parquet")
    p1 = pl.read_parquet(OUT / "pool_S1.parquet")
    dj = disjoint(e1, e0)
    res["S1_disjoint"] = {seg: excess_block(dj.filter(pl.col("seg") == sv), p1) for seg, sv in (("IS", 0), ("HO", 1))}
    res["S1_disjoint"]["share_of_events"] = dj.height / max(1, e1.height)
    res["payer_S1"] = payer(e1, p1)
    if (OUT / "ev_S2.parquet").exists():
        res["payer_S2"] = payer(pl.read_parquet(OUT / "ev_S2.parquet"), pl.read_parquet(OUT / "pool_S2.parquet"))
    (OUT / "study.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        for sid in (sys.argv[2:] or list(SETS)):
            build(sid)
    elif cmd == "analyse":
        analyse()
