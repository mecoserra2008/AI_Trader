"""POSFAC H-POS-4 (dRR25_30 leads the next-24h change of Bybit funding) and H-POS-5 (the running last-vs-index premium
nowcasts the next funding print), BTC and ETH.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name posfac -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.posfac.lead          # -> scratchpad/posfac/out/lead.json

POS-4: origins t0 = 16:00 UTC; y = f24(t0 + 24h) - f24(t0) in bp per 8h (FUNDR feat); regressors: coin intercepts, f24(t0),
its last two 24h changes, the daily change of deribit_svi iv_basis_ann_30 and dRR_d, dRR_(d-1), dRR_(d-2) (iv_rr25_30, day d
= the 08:00 fit known 08:01 <= t0). Per-segment pooled OLS, Driscoll-Kraay (lag 3), one-sided t on the summed dRR coefficients.
POS-5: origins at settlement + 4h; y = next raw rate (bp); baseline [last raw rate, f24]; + prem = mean (last - index) / index
over the 1h bars closing in (settlement, origin]; walk-forward yearly refits (F1 bounds), MSE, DM lag 3.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fundr import data as FD
from ai_trader.research.fundr import persist as FP
from ai_trader.research.posfac import common as C
from ai_trader.research.posfac.data import AS_OF, COIN, _lake, alt

BOUNDS = [int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) for y in (2023, 2024, 2025, 2026)] + [C.T_CUT]


# ====================================================================== POS-4
def pos4_frame(lk, sym: str) -> pl.DataFrame:
    ft = pl.read_parquet(FD.FEAT / f"{sym}.parquet").select("close_ms", "f24").sort("close_ms")
    tt, f24 = ft["close_ms"].to_numpy().astype(np.int64), ft["f24"].to_numpy() * 1e4
    pos = {int(v): k for k, v in enumerate(tt)}

    def at(ts):
        return np.array([f24[pos[int(x)]] if int(x) in pos else np.nan for x in ts])

    t0 = tt[tt % C.DAY == 16 * C.H]
    rows = {"t": t0, "sym": [sym] * len(t0), "f0": at(t0), "fp": at(t0 + C.DAY)}
    rows["y"] = rows["fp"] - rows["f0"]
    f1, f2 = at(t0 - C.DAY), at(t0 - 2 * C.DAY)
    rows["df0"], rows["df1"] = rows["f0"] - f1, f1 - f2
    coin = COIN[sym]
    day = (t0 // C.DAY).astype(np.int64)
    ser = {}
    for nm, sid in (("rr", "iv_rr25_30"), ("bs", "iv_basis_ann_30")):
        kn, ev, v = alt(lk, "deribit_svi", coin, sid)
        dd = dict(zip((ev // C.DAY).tolist(), zip(kn.tolist(), v.tolist(), strict=True), strict=True))
        ser[nm] = dd

    def lvl(nm, d, tref):
        r = ser[nm].get(int(d))
        return r[1] if (r is not None and r[0] <= tref) else np.nan

    for nm in ("rr", "bs"):
        L = {k: np.array([lvl(nm, d - k, t) for d, t in zip(day, t0, strict=True)]) for k in range(4)}
        rows[f"d{nm}0"] = L[0] - L[1]
        if nm == "rr":
            rows["drr1"], rows["drr2"] = L[1] - L[2], L[2] - L[3]
    return pl.DataFrame(rows)


def pos4(lk) -> dict:
    D = pl.concat([pos4_frame(lk, s) for s in C.MAJORS])
    cols = ["f0", "df0", "df1", "dbs0", "drr0", "drr1", "drr2"]
    for c in ["y", *cols]:
        D = D.filter(pl.col(c).is_finite())
    D = D.filter(pl.col("t") + C.DAY <= FP.T_END).sort("t", "sym")
    res = {}
    for seg, m in (("llm_in_sample", pl.col("t") < C.T_CUT), ("clean_holdout", pl.col("t") >= C.T_CUT)):
        S = D.filter(m)
        syms = S["sym"].to_numpy()
        X = np.column_stack([(syms == s).astype(float) for s in C.MAJORS] + [S[c].to_numpy() for c in cols])
        r = C.ols_dk(S["y"].to_numpy(), X, S["t"].to_numpy(), 3)
        c = np.zeros(X.shape[1])
        c[-3:] = 1
        est = float(c @ r["b"])
        se = float(np.sqrt(c @ r["V"] @ c))
        tt = est / se
        from scipy.stats import norm

        df_ = r["n"] - X.shape[1]
        res[seg] = {"n": r["n"], "n_dates": r["T"], "first": str(datetime.fromtimestamp(int(S["t"].min()) / 1000, UTC).date()),
                    "sum_drr": est, "se": se, "t": tt, "p_one": float(1 - norm.cdf(tt)), "p_neg": float(norm.cdf(tt)), "partial_r": float(tt / np.sqrt(tt * tt + df_)),
                    "coef": {k: {"b": float(r["b"][i + 2]), "t": float(r["b"][i + 2] / np.sqrt(r["V"][i + 2, i + 2]))} for i, k in enumerate(cols)},
                    "sd_y_bp": float(S["y"].std()), "sd_drr0": float(S["drr0"].std())}
    return res


# ====================================================================== POS-5
def pos5_frame(lk, sym: str) -> pl.DataFrame:
    f = pl.read_parquet(FD.FEAT / f"{sym}_funding.parquet").sort("ev")
    ev, kn, rate = f["ev"].to_numpy().astype(np.int64), f["kn"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float)
    r8 = FD.r8_series(ev, rate)
    k = np.where((np.diff(ev) == 8 * C.H) & (ev[:-1] % (8 * C.H) == 0))[0]
    o = ev[k] + 4 * C.H
    ok_last = kn[k] <= o
    f24 = FD.window_mean(ev, kn, r8, o, 24)
    bl = lk.bars(sym, "1h", AS_OF).select("close_ts", "known_ts", "close")
    bi = lk.bars(sym, "1h", AS_OF, price_type="index").select("close_ts", "known_ts", pl.col("close").alias("idx"))
    b = bl.join(bi.select("close_ts", "idx", pl.col("known_ts").alias("kn_i")), on="close_ts", how="inner").sort("close_ts")
    ct = b["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    kb = np.maximum(b["known_ts"].dt.epoch("ms").to_numpy(), b["kn_i"].dt.epoch("ms").to_numpy()).astype(np.int64)
    pr = (b["close"].to_numpy() - b["idx"].to_numpy()) / b["idx"].to_numpy()
    cp, cn = np.r_[0.0, np.cumsum(pr)], np.r_[0, np.arange(1, len(pr) + 1)]
    lo = np.searchsorted(ct, ev[k], side="right")
    hi = np.searchsorted(ct, o, side="right")
    n = cn[hi] - cn[lo]
    prem = np.where(n == 4, (cp[hi] - cp[lo]) / np.maximum(n, 1), np.nan)
    late = np.array([kb[h - 1] > oo + 60_000 if h > 0 else True for h, oo in zip(hi, o, strict=True)])
    prem[late] = np.nan                                   # the 4th bar closes at o and is known at o + 2 s: decision at o + 60 s (disclosed)
    return pl.DataFrame({"t": o, "sym": sym, "y": rate[k + 1] * 1e4, "last": np.where(ok_last, rate[k] * 1e4, np.nan), "f24": f24 * 1e4,
                         "prem": prem * 1e4})


def pos5(lk) -> dict:
    D = pl.concat([pos5_frame(lk, s) for s in C.MAJORS])
    for c in ("y", "last", "f24", "prem"):
        D = D.filter(pl.col(c).is_finite())
    D = D.sort("t", "sym")
    t, syms, y = D["t"].to_numpy(), D["sym"].to_numpy(), D["y"].to_numpy()
    X0 = np.column_stack([(syms == s).astype(float) for s in C.MAJORS] + [D["last"].to_numpy(), D["f24"].to_numpy()])
    X1 = np.column_stack([X0, D["prem"].to_numpy()])
    bounds = BOUNDS + [int(t.max()) + 1]
    p0, p1 = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        tr, te = t + 4 * C.H < a, (t >= a) & (t < b)
        for X, p in ((X0, p0), (X1, p1)):
            beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            p[te] = X[te] @ beta
    e0, e1 = (y - p0) ** 2, (y - p1) ** 2
    res = {"n_rows": D.height, "first": str(datetime.fromtimestamp(int(t.min()) / 1000, UTC).date()), "last": str(datetime.fromtimestamp(int(t.max()) / 1000, UTC).date())}
    for seg, lo, hi in (("llm_in_sample", C.T_OOS0, C.T_CUT), ("clean_holdout", C.T_CUT, int(t.max()) + 1)):
        m = (t >= lo) & (t < hi) & np.isfinite(e0) & np.isfinite(e1)
        g = pl.DataFrame({"t": t[m], "d": e0[m] - e1[m]}).group_by("t").agg(pl.col("d").mean()).sort("t")
        pc = {s: {"mse_base": float(e0[m & (syms == s)].mean()), "mse_aug": float(e1[m & (syms == s)].mean()),
                  "dm": C.dm(e0[m & (syms == s)] - e1[m & (syms == s)], 3)} for s in C.MAJORS}
        res[seg] = {"n_rows": int(m.sum()), "n_origins": g.height, "mse_base_bp2": float(e0[m].mean()), "mse_aug_bp2": float(e1[m].mean()),
                    "mse_ratio": float(e1[m].mean() / e0[m].mean()), "dm": C.dm(g["d"].to_numpy(), 3), "per_coin": pc, "sd_y_bp": float(y[m].std())}
    return res


def run() -> dict:
    lk = _lake()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "H-POS-4": pos4(lk), "H-POS-5": pos5(lk)}
    C.save("lead.json", res)
    return res


if __name__ == "__main__":
    r = run()
    for k in ("H-POS-4", "H-POS-5"):
        print(k, {s: (r[k][s].get("t") or r[k][s]["dm"]["t"]) for s in ("llm_in_sample", "clean_holdout")})
