"""CASCADE payer measurement: tail tests H-CASCADE-T1..T3 and descriptives D-CASCADE-P1 on history; proxy validations
H-CASCADE-V1 / V2 and descriptives D-CASCADE-P2 on the recorded liquidation window.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name casc_p -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cascade.tails          # -> data/research/cascade/tails.json

Tail rows: entry-eligible closes (|s_zoo| >= 0.30, side d = sign(s)) from 2022-01-01, y = d x ln(C_{t+6} / C_t) / (sigma4_t sqrt 6);
segment by the close (IS < 2026-07-01 <= HO; the 24h target must end by 2026-12-21 00:00). ES5 = - mean of the worst 5 % (a
positive loss); the bootstrap resamples whole UTC weeks (pooled coins), 2,000 reps, seed 20261227.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.cascade import book as K
from ai_trader.research.cascade import data as D
from ai_trader.research.fundr import crypto as FC

OUT = D.OUT
H, DAY, WEEK = D.H, D.DAY, 7 * D.DAY
IS0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
END = int(datetime(2026, 12, 21, tzinfo=UTC).timestamp() * 1000)
REC0 = int(datetime(2026, 11, 8, tzinfo=UTC).timestamp() * 1000)
REC1 = int(datetime(2026, 12, 21, tzinfo=UTC).timestamp() * 1000)
SEED, REPS = 20261227, 2000


# ------------------------------------------------------------------------------------------------------------- weighted ES
def es_w(y_sorted: np.ndarray, w: np.ndarray, q: float = 0.05) -> float:
    """ES of a weighted sample (y ascending): - weighted mean of the worst q share of total weight (partial last row)."""
    W = w.sum()
    if W <= 0:
        return float("nan")
    cw = np.cumsum(w)
    k = int(np.searchsorted(cw, q * W, side="left"))
    take = w[: k + 1].astype(float).copy()
    take[-1] -= cw[k] - q * W
    return float(-(y_sorted[: k + 1] * take).sum() / (q * W))


def es_diff_boot(y: np.ndarray, f: np.ndarray, week: np.ndarray, reps: int = REPS, seed: int = SEED) -> dict:
    """ES5(flagged) - ES5(unflagged) (> 0 = the flagged tail is worse) with a week-cluster bootstrap."""
    rng = np.random.default_rng(seed)
    uw, wi = np.unique(week, return_inverse=True)
    oa, ob = np.argsort(y[f]), np.argsort(y[~f])
    ya, yb = y[f][oa], y[~f][ob]
    wa, wb = wi[f][oa], wi[~f][ob]
    obs = es_w(ya, np.ones(len(ya))) - es_w(yb, np.ones(len(yb)))
    ds = np.empty(reps)
    for r in range(reps):
        cnt = np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw)).astype(float)
        ds[r] = es_w(ya, cnt[wa]) - es_w(yb, cnt[wb])
    ds = ds[np.isfinite(ds)]
    return {"diff": float(obs), "p_le0": float(np.mean(ds <= 0)), "p_ge0": float(np.mean(ds >= 0)), "ci90": [float(np.quantile(ds, 0.05)), float(np.quantile(ds, 0.95))]}


def describe(y: np.ndarray) -> dict:
    if len(y) < 20:
        return {"n": int(len(y))}
    s = np.sort(y)
    k = max(1, int(0.05 * len(s)))
    m, sd = float(y.mean()), float(y.std(ddof=1))
    return {"n": int(len(y)), "mean": m, "sd": sd, "kurt_excess": float(((y - m) ** 4).mean() / sd ** 4 - 3),
            "es5_left": float(-s[:k].mean()), "es5_right": float(s[-k:].mean()), "p_lt_m2": float((y < -2).mean()), "p_gt_2": float((y > 2).mean()),
            "q": {str(q): float(np.quantile(y, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}}


# ------------------------------------------------------------------------------------------------------------- history
def tail_rows() -> pl.DataFrame:
    rows = []
    for sym in D.L20:
        fr = pl.read_parquet(D.MODX / f"{sym}_frame.parquet")
        ft = pl.read_parquet(D.FEAT / f"{sym}.parquet")
        assert (fr["close_ms"] == ft["close_ms"]).all()
        f = {c: ft[c].to_numpy() for c in ft.columns}
        cms = fr["close_ms"].to_numpy().astype(np.int64)
        cl, s, sig = fr["close"].to_numpy(), fr["s"].to_numpy(), fr["sigma4"].to_numpy()
        n = len(cms)
        fwd = np.full(n, np.nan)
        fwd[:-6] = np.log(cl[6:] / cl[:-6])
        ok6 = np.zeros(n, bool)
        ok6[:-6] = (cms[6:] - cms[:-6]) == 24 * H
        side = np.sign(np.nan_to_num(s))
        elig = (np.abs(np.nan_to_num(s)) >= 0.30) & np.isfinite(sig) & (sig > 0) & ok6 & (cms >= IS0) & (cms + 24 * H <= END)
        y = side * fwd / (sig * np.sqrt(6))
        fl = {"F1": K.f1_masks(f), "F2": K.f2_masks(f), "F3": K.f3_masks(f)}
        up, dn = K.f1_masks(f)
        i = np.flatnonzero(elig & np.isfinite(y))
        d = {"sym": [sym] * len(i), "close_ms": cms[i], "side": side[i].astype(int), "y": y[i]}
        for k, (a, b) in fl.items():
            d[k] = np.where(side[i] > 0, a[i], b[i])
        d["F1_fade"] = np.where(side[i] > 0, dn[i], up[i])      # an entry-eligible close AGAINST a fresh cascade
        d["dloi72"], d["r72"] = f["dloi72"][i], f["r72"][i]
        rows.append(pl.DataFrame(d))
    return pl.concat(rows)


def history() -> dict:
    t = tail_rows()
    res: dict = {"n_rows": t.height}
    seg = {"llm_in_sample": t.filter(pl.col("close_ms") < CUT), "clean_holdout": t.filter(pl.col("close_ms") >= CUT)}
    for hid, k in (("H-CASCADE-T1", "F1"), ("H-CASCADE-T2", "F2"), ("H-CASCADE-T3", "F3")):
        res[hid] = {}
        for sg, x in seg.items():
            y, f = x["y"].to_numpy(), x[k].to_numpy()
            wk = x["close_ms"].to_numpy() // WEEK
            o = {"flag": describe(y[f]), "unflag": describe(y[~f])}
            if f.sum() >= 20:
                o["es5_diff"] = es_diff_boot(y, f, wk)
            res[hid][sg] = o
    # D-CASCADE-P1: states and OI build-up vs price
    p1: dict = {}
    for sg, x in seg.items():
        st = {}
        none = ~(x["F1"].to_numpy() | x["F1_fade"].to_numpy() | x["F2"].to_numpy() | x["F3"].to_numpy())
        for k in ("F1", "F1_fade", "F2", "F3"):
            st[k] = describe(x["y"].to_numpy()[x[k].to_numpy()])
        st["none"] = describe(x["y"].to_numpy()[none])
        a, b = x["dloi72"].to_numpy(), x["r72"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        p1[sg] = {"states": st, "corr_dloi72_r72_eligible": float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 10 else None}
    p1["bars"] = bar_descriptives()
    res["D-CASCADE-P1"] = p1
    return res


def bar_descriptives() -> dict:
    out: dict = {"per_coin_year": {}, "cascade_bars": {}, "liq_share": {}}
    zs, ds, dirs, years = [], [], [], []
    corr = {}
    liq = {"liqL_4": [], "liqS_4": [], "liqL_all": [], "liqS_all": []}
    for sym in D.L20:
        ft = pl.read_parquet(D.FEAT / f"{sym}.parquet").filter(pl.col("close_ms") >= IS0)
        f = {c: ft[c].to_numpy() for c in ft.columns}
        up, dn = K.cascade_bars(f["z_bar"], f["pct_doi_90"], 0.10, 2.0)
        cb = up | dn
        yr = (ft["close_ms"].cast(pl.Datetime("ms")).dt.year()).to_numpy()
        out["per_coin_year"][sym] = {str(y): int(cb[yr == y].sum()) for y in np.unique(yr)}
        zs.append(f["z_bar"][cb]); ds.append(f["doi_bar"][cb]); dirs.append(np.sign(f["z_bar"][cb])); years.append(yr[cb])
        a, b = f["dloi72"], f["r72"]
        ok = np.isfinite(a) & np.isfinite(b)
        corr[sym] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 100 else None
        for k in liq:
            v = f[k][np.isfinite(f[k])]
            liq[k].append(v)
    z, dd, dr = np.concatenate(zs), np.concatenate(ds), np.concatenate(dirs)
    out["cascade_bars"] = {"n": int(len(z)), "n_up_squeeze": int((dr > 0).sum()), "n_down_flush": int((dr < 0).sum()),
                           "median_abs_z": float(np.median(np.abs(z))), "median_doi_pct": float(100 * np.median(dd))}
    out["corr_dloi72_r72_all_closes"] = corr
    out["liq_share"] = {k: {str(q): float(np.quantile(np.concatenate(v), q)) for q in (0.5, 0.9, 0.99)} for k, v in liq.items()}
    return out


# ------------------------------------------------------------------------------------------------------------- recorded window
def recent_frames() -> pl.DataFrame:
    """4h closes in the recorded window with flow coverage: recorded liquidation USD in the bar and over the next 24h, as
    shares of OI notional; coverage = recorder minutes / possible."""
    rows = []
    for sym in D.L20:
        rc = pl.read_parquet(D.RECENT / f"{sym}.parquet").with_columns(pl.col("hour").dt.epoch("ms").alias("hms"))
        hms = rc["hms"].to_numpy()
        L, S = rc["liq_long_usd"].to_numpy(), rc["liq_short_usd"].to_numpy()
        nm = rc["n_min"].fill_null(0).to_numpy().astype(float)
        fr = pl.read_parquet(D.MODX / f"{sym}_frame.parquet")
        ft = pl.read_parquet(D.FEAT / f"{sym}.parquet")
        m = (fr["close_ms"] >= REC0 + 4 * H).to_numpy() & (fr["close_ms"] <= REC1).to_numpy()
        cms = fr["close_ms"].to_numpy()[m]
        cl = fr["close"].to_numpy()[m]
        f = {c: ft[c].to_numpy()[m] for c in ft.columns}

        def win(a: int, b: int, x: np.ndarray) -> np.ndarray:
            return np.array([x[(hms >= t + a) & (hms < t + b)].sum() for t in cms])

        oi_usd = f["oi"] * cl
        d = {"sym": [sym] * len(cms), "close_ms": cms, "z_bar": f["z_bar"], "pct_doi_90": f["pct_doi_90"], "liqL_4": f["liqL_4"], "liqS_4": f["liqS_4"],
             "bar_liq": (win(-4 * H, 0, L) + win(-4 * H, 0, S)) / oi_usd, "bar_cov": win(-4 * H, 0, nm) / 240.0,
             "nxt_long": win(0, 24 * H, L) / oi_usd, "nxt_short": win(0, 24 * H, S) / oi_usd, "nxt_cov": win(0, 24 * H, nm) / 1440.0}
        rows.append(pl.DataFrame(d))
    return pl.concat(rows)


def day_boot_mean_diff(y: np.ndarray, g: np.ndarray, day: np.ndarray, reps: int = REPS) -> dict:
    rng = np.random.default_rng(SEED)
    ud, di = np.unique(day, return_inverse=True)
    obs = float(y[g].mean() - y[~g].mean())
    ds = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud)).astype(float)[di]
        a, b = (w * g).sum(), (w * ~g).sum()
        if a > 0 and b > 0:
            ds.append((w * g * y).sum() / a - (w * ~g * y).sum() / b)
    ds = np.array(ds)
    return {"diff": obs, "p_le0": float(np.mean(ds <= 0)), "n_g": int(g.sum()), "n_other": int((~g).sum()), "n_days": int(len(ud))}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(a) < 10 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def recorded() -> dict:
    r = recent_frames()
    res: dict = {"n_closes": r.height}
    # V1: cascade bars vs same-size moves without the OI drop
    x = r.filter((pl.col("bar_cov") >= 0.5) & pl.col("z_bar").is_finite() & pl.col("pct_doi_90").is_finite() & (pl.col("z_bar").abs() >= 2.0))
    g = (x["pct_doi_90"].to_numpy() <= 0.10)
    y = np.log1p(1e4 * np.nan_to_num(x["bar_liq"].to_numpy()))
    day = x["close_ms"].to_numpy() // DAY
    v1 = day_boot_mean_diff(y, g, day) if g.sum() >= 3 and (~g).sum() >= 3 else {"n_g": int(g.sum()), "n_other": int((~g).sum())}
    big = r.filter((pl.col("bar_cov") >= 0.5) & pl.col("z_bar").is_finite() & (pl.col("z_bar").abs() >= 2.0) & pl.col("pct_doi_90").is_finite())
    v1["spearman_share_vs_minus_pct_doi"] = spearman(np.nan_to_num(big["bar_liq"].to_numpy()), -big["pct_doi_90"].to_numpy())
    v1["mean_share_bp"] = {"cascade": float(1e4 * np.nan_to_num(x["bar_liq"].to_numpy())[g].mean()) if g.any() else None,
                           "control": float(1e4 * np.nan_to_num(x["bar_liq"].to_numpy())[~g].mean()) if (~g).any() else None}
    res["H-CASCADE-V1"] = v1
    # V2: near-cluster share vs next-24h recorded liquidations on that side
    y2 = r.filter((pl.col("nxt_cov") >= 0.5) & pl.col("liqL_4").is_finite() & pl.col("liqS_4").is_finite())
    syms = y2["sym"].to_numpy()
    day2 = y2["close_ms"].to_numpy() // DAY

    def pooled(mask: np.ndarray) -> float:
        cs = []
        for s in np.unique(syms):
            mm = mask & (syms == s)
            cs.append(spearman(y2["liqL_4"].to_numpy()[mm], y2["nxt_long"].to_numpy()[mm]))
            cs.append(spearman(y2["liqS_4"].to_numpy()[mm], y2["nxt_short"].to_numpy()[mm]))
        cs = np.array(cs)
        return float(np.nanmean(cs)) if np.isfinite(cs).any() else float("nan")

    obs = pooled(np.ones(y2.height, bool))
    rng = np.random.default_rng(SEED)
    ud, di = np.unique(day2, return_inverse=True)
    bs = []
    for _ in range(1000):
        pick = rng.integers(0, len(ud), len(ud))
        cnt = np.bincount(pick, minlength=len(ud))
        idx = np.concatenate([np.flatnonzero(di == j).repeat(c) for j, c in enumerate(cnt) if c])
        sub = y2[idx]
        cs = []
        ss = sub["sym"].to_numpy()
        for s in np.unique(ss):
            mm = ss == s
            cs.append(spearman(sub["liqL_4"].to_numpy()[mm], sub["nxt_long"].to_numpy()[mm]))
            cs.append(spearman(sub["liqS_4"].to_numpy()[mm], sub["nxt_short"].to_numpy()[mm]))
        bs.append(np.nanmean(cs))
    bs = np.array(bs)
    res["H-CASCADE-V2"] = {"mean_spearman": obs, "p_le0": float(np.mean(bs <= 0)), "ci90": [float(np.nanquantile(bs, 0.05)), float(np.nanquantile(bs, 0.95))],
                           "n_closes": int(y2.height), "n_days": int(len(ud)), "reps": 1000}
    res["D-CASCADE-P2"] = depth_descriptives(r)
    return res


def depth_descriptives(r4: pl.DataFrame) -> dict:
    out: dict = {"per_coin": {}}
    ratios, nxt_abs, liq_all, in_casc, tot_liq = [], [], [], 0.0, 0.0
    for sym in D.L20:
        rc = pl.read_parquet(D.RECENT / f"{sym}.parquet").sort("hour").with_columns(pl.col("hour").dt.epoch("ms").alias("hms"))
        fr = pl.read_parquet(D.MODX / f"{sym}_frame.parquet")
        ft = pl.read_parquet(D.FEAT / f"{sym}.parquet")
        cms, sig = fr["close_ms"].to_numpy(), fr["sigma4"].to_numpy()
        up, dn = K.cascade_bars(ft["z_bar"].to_numpy(), ft["pct_doi_90"].to_numpy(), 0.10, 2.0)
        cb = up | dn
        h = rc["hms"].to_numpy()
        L, S = rc["liq_long_usd"].to_numpy(), rc["liq_short_usd"].to_numpy()
        db, da = rc["depth_bid_100"].to_numpy(), rc["depth_ask_100"].to_numpy()
        c1 = rc["close_1m"].to_numpy()
        ok = (h >= REC0) & (h < REC1)
        # which 4h bar each hour belongs to: the bar ending at the first close > hour
        j = np.searchsorted(cms, h, side="right")
        jj = np.minimum(j, len(cms) - 1)
        incb = (j < len(cms)) & cb[jj]
        liq = L + S
        tot_liq += float(liq[ok].sum())
        in_casc += float(liq[ok & incb].sum())
        rl = np.where(db > 0, L / db, np.nan)
        rs = np.where(da > 0, S / da, np.nan)
        rmax = np.fmax(rl, rs)
        # next-24h |move| in sigma4 units (sigma of the bar the hour starts in)
        hpos = {int(t): i for i, t in enumerate(h)}
        nx = np.array([abs(np.log(c1[hpos[int(t + 24 * H)]] / c1[i])) / (sig[max(jj[i] - 1, 0)] * np.sqrt(6))
                       if (int(t + 24 * H) in hpos and np.isfinite(c1[i]) and np.isfinite(c1[hpos.get(int(t + 24 * H), i)]) and c1[i] > 0) else np.nan
                       for i, t in enumerate(h)])
        m = ok & (liq > 0) & np.isfinite(rmax)
        ratios.append(rmax[m]); nxt_abs.append(nx[m]); liq_all.append(liq[ok])
        out["per_coin"][sym] = {"liq_usd": float(liq[ok].sum()), "hours_with_liq": int((ok & (liq > 0)).sum()),
                                "median_liq_over_depth": float(np.nanmedian(rmax[m])) if m.any() else None}
    ra, nx, la = np.concatenate(ratios), np.concatenate(nxt_abs), np.concatenate(liq_all)
    ls = np.sort(la)[::-1]
    k = max(1, int(0.01 * len(ls)))
    out["liq_over_depth_q"] = {str(q): float(np.nanquantile(ra, q)) for q in (0.5, 0.9, 0.99)}
    out["share_liq_usd_top1pct_hours"] = float(ls[:k].sum() / ls.sum()) if ls.sum() > 0 else None
    out["share_liq_usd_in_proxy_cascade_bars"] = in_casc / tot_liq if tot_liq else None
    ok = np.isfinite(nx) & np.isfinite(ra)
    if ok.sum() >= 30:
        t1, t2 = np.quantile(ra[ok], [1 / 3, 2 / 3])
        terc = np.where(ra[ok] <= t1, 0, np.where(ra[ok] <= t2, 1, 2))
        out["next24_abs_move_sigma_by_liq_depth_tercile"] = {str(i): {"n": int((terc == i).sum()), "median": float(np.median(nx[ok][terc == i])),
                                                                        "mean": float(np.mean(nx[ok][terc == i]))} for i in range(3)}
    out["n_hours_with_liq"] = int(len(ra))
    return out


def run() -> dict:
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "history": history(), "recorded": recorded()}
    h = res["history"]
    v = {}
    for hid in ("H-CASCADE-T1", "H-CASCADE-T2", "H-CASCADE-T3"):
        segv = {}
        for sg in ("llm_in_sample", "clean_holdout"):
            e = h[hid][sg].get("es5_diff")
            if e is None:
                segv[sg] = "inconclusive"
            elif e["diff"] > 0 and e["p_le0"] < 0.05:
                segv[sg] = "supports"
            elif e["diff"] < 0 and e["p_ge0"] < 0.05:
                segv[sg] = "contradicts"
            else:
                segv[sg] = "inconclusive"
        ov = "supports" if segv["llm_in_sample"] == "supports" and segv["clean_holdout"] == "supports" else (
            "contradicts" if segv["llm_in_sample"] == "contradicts" else "inconclusive")
        v[hid] = {"verdict": ov, **segv}
    rec = res["recorded"]
    for hid in ("H-CASCADE-V1", "H-CASCADE-V2"):
        e = rec[hid]
        d = e.get("diff", e.get("mean_spearman"))
        p = e.get("p_le0")
        ok = d is not None and p is not None and np.isfinite(d)
        ho = "supports" if (ok and d > 0 and p < 0.05) else ("contradicts" if (ok and d < 0 and p > 0.95) else "inconclusive")
        v[hid] = {"verdict": ho, "clean_holdout": ho}
    res["verdicts"] = v
    (OUT / "tails.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    h = r["history"]
    print(json.dumps({"verdicts": r["verdicts"],
                      "T": {k: {s: (h[k][s]["flag"].get("n"), h[k][s]["flag"].get("es5_left"), h[k][s]["unflag"].get("es5_left"), h[k][s].get("es5_diff"))
                                for s in ("llm_in_sample", "clean_holdout")} for k in ("H-CASCADE-T1", "H-CASCADE-T2", "H-CASCADE-T3")},
                      "V1": r["recorded"]["H-CASCADE-V1"], "V2": r["recorded"]["H-CASCADE-V2"]}, indent=1, default=float))
