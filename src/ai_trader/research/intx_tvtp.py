"""INTX H-INTX-4: the reviewed TVTP MS-VAR (ai_trader.research.tvtp_msvar) on crypto pairs, weekdays vs weekends.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_tvtp run --pair BTC_ETH   -> data/research/intx/tvtp/<pair>.npz
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_tvtp eval                 -> data/research/intx/tvtp_eval.json

y_t = (z_A, z_B) from the INTX 1h panel (vol-standardised, clipped at +-8), divided by hour-of-week rms factors from the
training window of each fold (TVTP, constant-transition MS and the K = 1 VAR all see the same scaled y, so the Jacobian
cancels). Drivers z_{t-1} = expanding z of (mean funding pct of the legs, 24 h d log of the legs' summed USD OI, mean log
RV of the legs). Student-t emissions nu = 5, p = 1, K in {2, 3} by tvtp_study.select_spec on the rows before the first
origin. Semiannual expanding origins from 2023-07-01; each refit is aligned to and warm-started from the previous one
(the walk_forward logic of tvtp_msvar), the 2026-07-01 fit (rows < cutoff) forecasts the holdout.
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import OUT, T2_ALTS, load_panel
from ai_trader.research.intx_var import how_bucket
from ai_trader.research.tvtp_msvar import TVTPMSVAR
from ai_trader.research.tvtp_study import build_design, expanding_z, select_spec

TDIR = OUT / "tvtp"
PAIRS = {"BTC_ETH": ("BTCUSDT", "ETHUSDT"), "BTC_SOL": ("BTCUSDT", "SOLUSDT"), "ETH_SOL": ("ETHUSDT", "SOLUSDT"),
         "BTC_T2": ("BTCUSDT", "T2")}
ORIGINS = [datetime(2023, 7, 1, tzinfo=UTC)] + [datetime(y, m, 1, tzinfo=UTC) for y in (2024, 2025, 2026) for m in (1, 7)]
ORIGIN_MS = [int(o.timestamp() * 1000) for o in ORIGINS]
GRID = [(2, 1, 5.0), (3, 1, 5.0)]
CLIP = 8.0


def factory(K: int, n_init: int):
    return lambda: TVTPMSVAR(K=K, p=1, l2=1.0, cov_prior=2.0, n_init=n_init, seed=0, nu=5.0, max_iter=120, tol=1e-6)


def leg(df: pl.DataFrame, name: str) -> dict[str, np.ndarray]:
    """Per-hour leg series on the common grid: z, fund_pct, oiusd, logrv (T2 basket = members' means / sums)."""
    if name != "T2":
        g = df.filter(pl.col("symbol") == name).sort("ts")
        f = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).fill_nan(np.nan).to_numpy()   # noqa: E731
        return {"ts": g["ts"].to_numpy(), "z": f("z"), "fpct": f("fund_pct"), "oiusd": f("oiusd"), "lrv": f("logrv")}
    g = df.filter(pl.col("symbol").is_in(list(T2_ALTS)) & pl.col("in_t2")).with_columns(
        pl.col(["z", "fund_pct", "oiusd", "logrv"]).fill_nan(None))
    a = g.group_by("ts").agg(pl.col("z").mean(), pl.col("fund_pct").mean(), pl.col("oiusd").sum(), pl.col("logrv").mean(),
                             pl.col("z").is_not_null().sum().alias("nz")).sort("ts")
    full = df.filter(pl.col("symbol") == "BTCUSDT").select("ts").sort("ts").join(a, on="ts", how="left")
    f = lambda c: full[c].cast(pl.Float64).fill_null(np.nan).to_numpy()   # noqa: E731
    z = np.where(f("nz") >= 2, f("z"), np.nan)
    return {"ts": full["ts"].to_numpy(), "z": z, "fpct": f("fund_pct"), "oiusd": f("oiusd"), "lrv": f("logrv")}


def dataset(df: pl.DataFrame, pair: str) -> dict:
    a, b = (leg(df, x) for x in PAIRS[pair])
    assert np.array_equal(a["ts"], b["ts"])
    ts = a["ts"]
    y = np.clip(np.c_[a["z"], b["z"]], -CLIP, CLIP)
    oi = a["oiusd"] + b["oiusd"]
    loi = np.log(np.where(oi > 0, oi, np.nan))
    d24 = np.r_[np.full(24, np.nan), loi[24:] - loi[:-24]]
    raw = np.c_[(a["fpct"] + b["fpct"]) / 2, d24, (a["lrv"] + b["lrv"]) / 2]
    Z = np.column_stack([expanding_z(raw[:, j], 200) for j in range(3)])
    valid = np.isfinite(y).all(1) & np.isfinite(Z).all(1)
    seg = np.cumsum(~valid)
    return {"ts": ts, "y": y, "Z": Z, "valid": valid, "seg": np.where(valid, 0, seg), "hb": how_bucket(ts, 1)}


def how_rms(y: np.ndarray, hb: np.ndarray, train: np.ndarray, kappa: float = 20.0) -> np.ndarray:
    s = np.ones((168, y.shape[1]))
    for j in range(y.shape[1]):
        ok = train & np.isfinite(y[:, j])
        tot = float(np.mean(y[ok, j] ** 2))
        n = np.bincount(hb[ok], minlength=168).astype(float)
        s2 = np.bincount(hb[ok], weights=y[ok, j] ** 2, minlength=168)
        s[:, j] = np.sqrt((s2 + kappa * tot) / (n + kappa))
    return s


def run_pair(pair: str) -> dict:
    df = load_panel("1h")
    ds = dataset(df, pair)
    del df
    ts = ds["ts"]
    tsec = (ts // 1000).astype(np.int64)
    t0 = time.time()
    # spec selection on rows before the first origin (scale from those rows)
    pre = ts < ORIGIN_MS[0]
    s0 = how_rms(ds["y"], ds["hb"], pre & ds["valid"])
    ds_sel = {**ds, "y": ds["y"] / s0[ds["hb"]], "ts": tsec.astype("datetime64[s]"), "Xe": None}
    sel = select_spec(ds_sel, ORIGINS[0], GRID, n_init=2)
    K = int(sel["best"]["K"])
    print(f"{pair}: K={K} ({time.time() - t0:.0f}s)", flush=True)
    names = ("tvtp", "ctp", "var")
    pll = {k: np.full(len(ts), np.nan) for k in names}
    prev: dict[str, TVTPMSVAR | None] = {k: None for k in names}
    fits = []
    bounds = ORIGIN_MS + [int(ts[-1]) + 1]
    for f, (o, o2) in enumerate(zip(bounds[:-1], bounds[1:])):
        tr = (ts < o) & ds["valid"]
        s = how_rms(ds["y"], ds["hb"], tr)
        ys = ds["y"] / s[ds["hb"]]
        Yt, X, Zc, rows = build_design(ys, ds["Z"], None, ds["seg"], 1)
        Zc0 = np.ones((len(Yt), 1))
        fit_m = ts[rows] < o
        upto = ts[rows] < o2
        test = (ts[rows] >= o) & upto
        rec = {"fold": f, "origin": o, "n_train": int(fit_m.sum()), "n_test": int(test.sum())}
        for k in names:
            Kk = 1 if k == "var" else K
            m = factory(Kk, 2 if prev[k] is None else 1)()
            start = prev[k].params() if prev[k] is not None else None
            zc = Zc if k == "tvtp" else Zc0
            tf0 = time.time()
            m.fit_design(Yt[fit_m], X[fit_m], zc[fit_m], start=start)
            if prev[k] is not None and Kk > 1:
                m.align_to(prev[k])
            r = m.filter_design(Yt[upto], X[upto], zc[upto])
            idx = np.flatnonzero(upto)
            tsel = test[upto]
            pll[k][rows[idx[tsel]]] = r["pll"][tsel]
            rec[k] = {"ll": float(m.ll), "iters": int(m.iters), "converged": bool(m.converged),
                      "min_occupancy": float(m.min_occupancy), "sec": time.time() - tf0}
            if k == "tvtp":
                rec["W"] = m.W.tolist()
            prev[k] = m
        fits.append(rec)
        print(f"  {pair} fold {f}: n_tr {rec['n_train']} n_te {rec['n_test']} "
              f"({', '.join(f'{k} {rec[k]['sec']:.0f}s/{rec[k]['iters']}it' for k in names)})", flush=True)
    TDIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TDIR / f"{pair}.npz", ts=ts, hb=ds["hb"], **{f"pll_{k}": v for k, v in pll.items()})
    out = {"pair": pair, "K": K, "spec": sel, "fits": fits, "runtime_sec": time.time() - t0}
    C.save_json(f"tvtp/{pair}.json", out)
    return out


def evaluate() -> dict:
    cells = []
    for pair in PAIRS:
        p = TDIR / f"{pair}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        ts, hb = z["ts"], z["hb"]
        weekend = hb >= 5 * 24
        for lab, msk in (("weekday", ~weekend), ("weekend", weekend)):
            c = {"pair": pair, "part": lab}
            d1 = z["pll_tvtp"] - z["pll_ctp"]
            d2 = z["pll_tvtp"] - z["pll_var"]
            for seg, sm in C.seg_mask(ts).items():
                m = msk & sm & np.isfinite(d1) & np.isfinite(d2)
                if m.sum() < 30:
                    continue
                a, b = C.dm(d1[m]), C.dm(d2[m])
                key = "is" if seg == "llm_in_sample" else "ho"
                c[f"{key}_vs_ctp"], c[f"{key}_vs_svar"] = a, b
                # cell p = max of the two one-sided p; mean = min of the two means (both must win)
                c[key] = {"mean": min(a["mean"], b["mean"]), "p_gt": max(a["p_gt"], b["p_gt"]),
                          "p_lt": min(a["p_lt"], b["p_lt"]), "n": a["n"]}
                c[f"{key}_ctp_minus_var"] = C.dm(z["pll_ctp"][m] - z["pll_var"][m])
            cells.append(c)
    res = {"cells": cells, **C.fc_verdict(cells)}
    C.save_json("tvtp_eval.json", res)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--pair", nargs="*", default=list(PAIRS))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        for p in a.pair:
            if (TDIR / f"{p}.npz").exists():
                print("skip", p)
                continue
            run_pair(p)
    else:
        print(evaluate()["verdict"])


if __name__ == "__main__":
    main()
