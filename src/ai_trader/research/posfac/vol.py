"""POSFAC H-POS-2: does a crowding block (|Bybit funding z|, |account buy-ratio z|, 72h OI build-up) lower next-7d RV QLIKE
beyond log-HAR + DVOL (BTC, ETH)? The |funding z| arm is partly a re-read of H-LEV6's exploratory finding (block header).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name posfac -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.posfac.vol          # -> scratchpad/posfac/out/vol.json

Daily origins o = 00:00 UTC. RV from Bybit 1h log returns (surf.data.hourly: Deribit perp before the first Bybit bar).
Target ln(RV_7 / 7), RV_7 = sum r^2 over bars closing in (o, o + 7d]. Regressors known at o: ln RV_d / RV_w / RV_m, ln(DVOL^2 /
365) (latest dvol_close known at o), |z1| and |z5| from the factor frames, dloi72 (lake open_interest 4h, known_ts).
Expanding OLS with coin intercepts refit on the first day of each month on rows whose target ended before the refit,
training from 2021-09-01; variance forecast exp(fit + s^2 / 2); QLIKE; DM on the per-date mean difference (NW lag 7).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.posfac import common as C

TRAIN0 = int(datetime(2021, 9, 1, tzinfo=UTC).timestamp() * 1000)
BASE = ["lrv_d", "lrv_w", "lrv_m", "ldvol"]
ARMS = {"block": ["afz", "alz", "dloi72"], "funding_only_relead_LEV6": ["afz"], "ls_only": ["alz"], "oi_only": ["dloi72"]}


def coin_frame(lk, asset: str) -> pl.DataFrame:
    from ai_trader.research.fundr import data as FD
    from ai_trader.research.surf import data as SD

    sym = asset + "USDT"
    grid, _, r = SD.hourly(lk, asset)
    r2 = np.where(np.isfinite(r), r * r, 0.0)
    bad = (~np.isfinite(r)).astype(int)
    cs, cb = np.r_[0.0, np.cumsum(r2)], np.r_[0, np.cumsum(bad)]
    o = grid[(grid % C.DAY == 0) & (grid >= TRAIN0 - 40 * C.DAY)]
    i = np.searchsorted(grid, o) + 1                     # cs index after the bar closing at o

    def win(a, b):                                       # bars closing in (o + a h, o + b h]
        lo, hi = i + a, i + b
        ok = (lo >= 1) & (hi <= len(cs) - 1)
        s = np.full(len(o), np.nan)
        s[ok] = cs[hi[ok]] - cs[lo[ok]]
        s[ok & ((cb[np.clip(hi, 0, len(cb) - 1)] - cb[np.clip(lo, 0, len(cb) - 1)]) > 0)] = np.nan
        return s

    rv7, rvd, rvw, rvm = win(0, 168), win(-24, 0), win(-168, 0) / 7, win(-720, 0) / 30
    a = lk.read_asof("alt_series", SD.AS_OF, symbols=[asset], filters={"source": "deribit", "series_id": "dvol_close"},
                     columns=["event_ts", "known_ts", "value"]).sort("event_ts")
    dv = C.asof_value(a["known_ts"].dt.epoch("ms").to_numpy(), a["event_ts"].dt.epoch("ms").to_numpy(), a["value"].to_numpy().astype(float), o, C.DAY)
    fr = pl.read_parquet(C.out(f"factor_{sym}.parquet")).select("t", "z1", "z5")
    src = FD.lake_series(sym)
    jo, jp = C.latest_known(src["oi_kn"], o), C.latest_known(src["oi_kn"], o - 72 * C.H)
    with np.errstate(divide="ignore", invalid="ignore"):
        d72 = np.where((jo >= 0) & (jp >= 0), np.log(src["oi"][np.maximum(jo, 0)]) - np.log(src["oi"][np.maximum(jp, 0)]), np.nan)
    stale = (jo >= 0) & (o - src["oi_kn"][np.maximum(jo, 0)] > C.DAY)
    d72[stale | ~np.isfinite(d72)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        df = pl.DataFrame({"t": o, "sym": sym, "rv7": rv7 / 7, "y": np.log(rv7 / 7), "lrv_d": np.log(rvd), "lrv_w": np.log(rvw), "lrv_m": np.log(rvm),
                           "ldvol": np.log((dv / 100) ** 2 / 365), "dloi72": d72})
    df = df.join(fr, on="t", how="left").with_columns(pl.col("z1").abs().alias("afz"), pl.col("z5").abs().alias("alz")).drop("z1", "z5")
    return df.fill_null(float("nan"))


def walk(D: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """Out-of-sample variance forecasts (monthly expanding refits) for rows from 2023-01-01; NaN elsewhere."""
    t = D["t"].to_numpy()
    syms = D["sym"].to_numpy()
    X = np.column_stack([(syms == s).astype(float) for s in C.MAJORS] + [D[c].to_numpy() for c in cols])
    y = D["y"].to_numpy()
    f = np.full(len(t), np.nan)
    starts = []
    for yy in range(2023, 2027):
        for mm in range(1, 13):
            starts.append(int(datetime(yy, mm, 1, tzinfo=UTC).timestamp() * 1000))
    starts.append(int(t.max()) + 1)
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        te = (t >= a) & (t < b)
        if not te.any():
            continue
        tr = (t + 7 * C.DAY < a) & (t >= TRAIN0)
        beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        s2 = float(np.mean((y[tr] - X[tr] @ beta) ** 2))
        f[te] = np.exp(X[te] @ beta + s2 / 2)
    return f


def run() -> dict:
    from ai_trader.research.posfac.data import _lake

    lk = _lake()
    D = pl.concat([coin_frame(lk, a) for a in ("BTC", "ETH")])
    allc = BASE + ARMS["block"]
    D = D.filter(pl.col("t") >= TRAIN0)
    for c in ["y", *allc]:
        D = D.filter(pl.col(c).is_finite())
    D = D.sort("t", "sym")
    t, rv = D["t"].to_numpy(), D["rv7"].to_numpy()
    f0 = walk(D, BASE)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "n_rows": D.height,
           "first": str(datetime.fromtimestamp(int(t.min()) / 1000, UTC).date()), "last": str(datetime.fromtimestamp(int(t.max()) / 1000, UTC).date())}
    segs = (("llm_in_sample", C.T_OOS0, C.T_CUT), ("clean_holdout", C.T_CUT, int(t.max()) + 1))
    arms = {}
    for nm, extra in ARMS.items():
        f1 = walk(D, BASE + extra)
        q0, q1 = C.qlike(rv, f0), C.qlike(rv, f1)
        o = {}
        for seg, lo, hi in segs:
            m = (t >= lo) & (t < hi) & np.isfinite(q0) & np.isfinite(q1)
            g = pl.DataFrame({"t": t[m], "d": q0[m] - q1[m]}).group_by("t").agg(pl.col("d").mean()).sort("t")
            d = g["d"].to_numpy()
            if nm == "block":
                g.with_columns(pl.lit(seg).alias("seg")).write_parquet(C.out(f"d_pos2_{seg}.parquet"))
            pc = {}
            for s in C.MAJORS:
                mm = m & (D["sym"].to_numpy() == s)
                pc[s] = {"qlike_base": float(q0[mm].mean()), "qlike_aug": float(q1[mm].mean()), "dm": C.dm(q0[mm] - q1[mm], 7)}
            o[seg] = {"n_rows": int(m.sum()), "n_dates": int(len(d)), "qlike_base": float(q0[m].mean()), "qlike_aug": float(q1[m].mean()),
                      "dm": C.dm(d, 7), "sr_ann_d": float(d.mean() / d.std(ddof=1) * math.sqrt(365)), "per_coin": pc}
        arms[nm] = o
    res["arms"] = arms
    # descriptive: full-IS OLS of the block with Driscoll-Kraay (lag 7) for interpretation
    I = D.filter(pl.col("t") < C.T_CUT)
    syms = I["sym"].to_numpy()
    X = np.column_stack([(syms == s).astype(float) for s in C.MAJORS] + [I[c].to_numpy() for c in allc])
    r = C.ols_dk(I["y"].to_numpy(), X, I["t"].to_numpy(), 7)
    se = np.sqrt(np.diag(r["V"]))
    res["is_ols_dk"] = {c: {"b": float(r["b"][k + 2]), "t": float(r["b"][k + 2] / se[k + 2])} for k, c in enumerate(allc)}
    C.save("vol.json", res)
    return res


if __name__ == "__main__":
    r = run()
    for k, v in r["arms"].items():
        print(k, {s: (v[s]["dm"]["t"], v[s]["qlike_base"], v[s]["qlike_aug"]) for s in v})
    print(r["is_ols_dk"])
