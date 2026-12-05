"""NNX order-flow tiers: Tier C book features (H-NNX-10/11) and the forward scorer for H-NNX-8..11. Research only.

    PYTHONIOENCODING=utf-8 uv run --extra ml python -m ai_trader.research.nnx_tierc fit       internal test + frozen heads
    NNX_AS_OF=2027-02-01T00:10:00+00:00 ... python -m ai_trader.research.nnx_data build       (forward panel, own cache)
    NNX_AS_OF=2027-02-01T00:10:00+00:00 ... python -m ai_trader.research.nnx_tierc forward [--record]

Tier C features at origin t (minutes of flow_1m with event_ts in [t - 60 min, t) and known_ts <= t + 2 s; the 15-minute
versions use [t - 15 min, t)): obi_l1 / obi_10 / obi_50 means over 60 and 15 min (weighted by book_cov), OFI over 60 min
divided by the mean 25 bp depth in base units, spread_bps and log 25 bp depth (bid + ask) over 60 min as z vs the
previous 24 hourly values (>= 12), micro_bps (60 min), log trade count over 60 min vs the previous 24 hourly values,
liquidation notional over 60 min (log1p, z vs the previous 168 hourly values, >= 48; 0 notional counts). Usable iff
>= 50 minutes are present and the mean book_cov >= 0.8.
Heads (nnx.ResHead, 3 seeds): control = NNX-Q quantiles + Tier B; treatment = + Tier C. NNX-Q = the walk-forward quarter
model (out of sample); for forward rows the frozen 2026-10-01 model.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.ml import nnx as nx
from ai_trader.research import nnx_data as D
from ai_trader.research import nnx_study as ns

TIER_C = ("obi_l1_60", "obi_10_60", "obi_50_60", "obi_l1_15", "obi_10_15", "obi_50_15", "ofi_60", "spread_z", "depth_z",
          "micro_60", "lint_60", "liq_z")
C_START = datetime(2026, 11, 7, tzinfo=UTC)
TRAIN_END = datetime(2026, 11, 24, 22, tzinfo=UTC)  # last training origin (label 23:00, 1 h embargo before 11-25)
TEST_START = datetime(2026, 11, 25, tzinfo=UTC)
FWD_START = datetime(2026, 12, 5, tzinfo=UTC)
FWD_END = datetime(2027, 1, 31, 23, tzinfo=UTC)
FWD_END_B = datetime(2027, 2, 28, 23, tzinfo=UTC)


def tier_c_features(symbols: list[str], as_of: datetime, start: datetime = C_START) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    lake = Lake()
    out = []
    for sym in symbols:
        m = lake.read_asof("flow_1m", as_of, symbols=[sym], start=start - timedelta(days=2), filters={"venue": "bybit", "category": "linear"})
        if m.height == 0:
            continue
        m = m.sort("event_ts").with_columns(
            (pl.col("event_ts").dt.truncate("1h") + pl.duration(hours=1)).alias("origin"),
            pl.col("event_ts").dt.minute().alias("mi"))
        # point in time: the minute must be known by origin + 2 s
        m = m.filter(pl.col("known_ts") <= pl.col("origin") + pl.duration(seconds=2))
        m = m.with_columns(((pl.col("depth_bid_25") + pl.col("depth_ask_25")) / pl.col("mid")).alias("dep_base"),
                           (pl.col("n_buy") + pl.col("n_sell")).alias("ntr"))
        w = pl.col("book_cov")

        def wmean(c):
            return (pl.col(c) * w).sum() / w.sum()

        g = m.group_by("origin").agg(
            pl.len().alias("n_min"), w.mean().alias("cov"),
            wmean("obi_l1").alias("obi_l1_60"), wmean("obi_10").alias("obi_10_60"), wmean("obi_50").alias("obi_50_60"),
            ((pl.col("obi_l1") * w).filter(pl.col("mi") >= 45).sum() / w.filter(pl.col("mi") >= 45).sum()).alias("obi_l1_15"),
            ((pl.col("obi_10") * w).filter(pl.col("mi") >= 45).sum() / w.filter(pl.col("mi") >= 45).sum()).alias("obi_10_15"),
            ((pl.col("obi_50") * w).filter(pl.col("mi") >= 45).sum() / w.filter(pl.col("mi") >= 45).sum()).alias("obi_50_15"),
            (pl.col("ofi").sum() / pl.col("dep_base").mean()).alias("ofi_60"),
            wmean("spread_bps").alias("spr"), (pl.col("dep_base") * pl.col("mid")).mean().log().alias("ldep"),
            wmean("micro_bps").alias("micro_60"), pl.col("ntr").sum().log1p().alias("lntr"),
        ).sort("origin")
        grid = pl.DataFrame({"origin": pl.datetime_range(g["origin"].min(), g["origin"].max(), "1h", eager=True, time_zone="UTC")}).with_columns(
            pl.col("origin").cast(g["origin"].dtype))
        g = grid.join(g, on="origin", how="left")

        def zprev(c, wnd, mn):
            prev = pl.col(c).shift(1)
            return (pl.col(c) - prev.rolling_mean(wnd, min_samples=mn)) / prev.rolling_std(wnd, min_samples=mn)

        g = g.with_columns(zprev("spr", 24, 12).clip(-6, 6).alias("spread_z"), (pl.col("ldep") - pl.col("ldep").shift(1).rolling_mean(24, min_samples=12)).clip(-5, 5).alias("depth_z"),
                           (pl.col("lntr") - pl.col("lntr").shift(1).rolling_mean(24, min_samples=12)).clip(-5, 5).alias("lint_60"))
        lq = lake.read_asof("liquidations", as_of, symbols=[sym], start=start - timedelta(days=8), filters={"venue": "bybit"})
        if lq.height:
            lq = lq.with_columns((pl.col("event_ts").dt.truncate("1h") + pl.duration(hours=1)).alias("origin"), (pl.col("price") * pl.col("size")).alias("notional"))
            lq = lq.filter(pl.col("known_ts") <= pl.col("origin") + pl.duration(seconds=2)).group_by("origin").agg(pl.col("notional").sum().alias("liq"))
            lq = lq.with_columns(pl.col("origin").cast(g["origin"].dtype))
            g = g.join(lq, on="origin", how="left")
        else:
            g = g.with_columns(pl.lit(None, dtype=pl.Float64).alias("liq"))
        liq_first = lq["origin"].min() if lq.height else None
        g = g.with_columns(pl.col("liq").fill_null(0.0).log1p().alias("lliq"))
        g = g.with_columns(zprev("lliq", 168, 48).clip(-6, 6).alias("liq_z"))
        if liq_first is not None:
            g = g.with_columns(pl.when(pl.col("origin") < liq_first).then(None).otherwise(pl.col("liq_z")).alias("liq_z"))
        g = g.with_columns(pl.lit(sym).alias("symbol"), ((pl.col("n_min") >= 50) & (pl.col("cov") >= 0.8)).fill_null(False).alias("usable"))
        out.append(g.select("symbol", "origin", "usable", "n_min", "cov", *TIER_C))
    return pl.concat(out, how="vertical_relaxed").filter(pl.col("origin") >= start)


def attach(P: dict, rows_ti: np.ndarray, rows_ni: np.ndarray, F: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Tier C matrix (n, len(TIER_C)) and usable mask for panel rows."""
    syms = P["symbols"].tolist()
    F = F.with_columns(pl.col("origin").dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).alias("o_us"))
    key = {(s, int(o)): i for i, (s, o) in enumerate(zip(F["symbol"].to_list(), F["o_us"].to_list(), strict=True))}
    M = F.select(*TIER_C).to_numpy().astype(float)
    U = F["usable"].to_numpy()
    idx = np.array([key.get((syms[int(n)], int(P["ts"][int(t)])), -1) for t, n in zip(rows_ti, rows_ni, strict=True)])
    X = np.full((len(idx), len(TIER_C)), np.nan)
    ok = idx >= 0
    X[ok] = M[idx[ok]]
    use = np.zeros(len(idx), dtype=bool)
    use[ok] = U[idx[ok]]
    use &= np.all(np.isfinite(X[:, :11]), axis=1)  # liq_z may be missing before liquidations start -> 0 after std
    return X, use


def _heads(Xa: np.ndarray, Y, raw0, tr: np.ndarray, ts: np.ndarray):
    fit, val = ns.val_split(ts[tr])
    tri = np.nonzero(tr)[0]
    st = ns.Std(Xa[tri[fit]])
    fits = [nx.train("res", {"n_in": Xa.shape[1], "width": 32}, st(Xa[tri[fit]]), Y[tri[fit]], st(Xa[tri[val]]), Y[tri[val]], seed=sd,
                     Rf=raw0[tri[fit]], Rv=raw0[tri[val]]) for sd in ns.SEEDS]
    qv = np.mean([nx.predict(f, st(Xa[tri[val]]), raw0[tri[val]]) for f in fits], 0)
    puv, _ = ns._probs(qv)
    Yv = Y[tri[val]].astype(float)
    ok = np.isfinite(Yv[:, 0])
    iso = nx.Iso(puv[ok, 0], (Yv[ok, 0] > 0).astype(float))
    return fits, st, iso


def _apply(fits, st, iso, Xa, raw0):
    q = np.mean([nx.predict(f, st(Xa), raw0) for f in fits], 0)
    pu, _ = ns._probs(q)
    return q, iso(pu[:, 0])


def _compare(qT, qC, puT, puC, Y, ts, lag: int = 2) -> dict:
    out = {}
    for k, h in ((0, 1), (1, 4)):
        m = np.isfinite(Y[:, k])
        z = Y[m, k].astype(float)
        out[h] = {"treat_minus_ctrl": _nw(nx.qs(z, qT[m, k]) - nx.qs(z, qC[m, k]), ts[m], lag), "n": int(m.sum()),
                  "qs_treat": float(nx.qs(z, qT[m, k]).mean()), "qs_ctrl": float(nx.qs(z, qC[m, k]).mean())}
    m = np.isfinite(Y[:, 0])
    yu = (Y[m, 0] > 0).astype(float)
    out["brier_1h"] = {"treat_minus_ctrl": _nw((puT[m] - yu) ** 2 - (puC[m] - yu) ** 2, ts[m], lag), "n": int(m.sum())}
    return out


def _nw(x, ts, lag):
    _, d = nx.per_day(x, ts // ns.DAY)
    r = nx.nw(d, lag)
    r["n_days"] = int(len(d))
    return r


def fit() -> dict:
    import torch

    P = D.load_panel()
    for k in ("X", "M"):
        P.pop(k)  # memory
    C = ns.collect(P)
    m = C["ts"] >= ns.us(C_START)
    idx = np.nonzero(m)[0]
    ti, ni = C["ti"][idx].astype(np.int64), C["ni"][idx].astype(np.int64)
    F = tier_c_features(P["symbols"].tolist(), D.AS_OF)
    Xc, use = attach(P, ti, ni, F)
    Bf = P["B"][ti, ni].astype(float)
    use &= np.all(np.isfinite(Bf[:, :6]), axis=1)  # mkt_timb_1 optional (as in nnx_study.tierb)
    idx, ti, ni, Xc, Bf = idx[use], ti[use], ni[use], Xc[use], Bf[use]
    ts = C["ts"][idx]
    qN = C["qN"][idx]
    Y = C["Z"][idx].astype(np.float32)
    raw0 = nx.raw_from_quantiles(qN).astype(np.float32)
    Q = qN.reshape(len(idx), -1)
    Xc = np.nan_to_num(Xc, nan=np.nan)
    XC, XT = np.c_[Q, Bf], np.c_[Q, Bf, Xc]
    res = {"n_rows": int(len(idx)), "n_hours": int(len(np.unique(ts))), "coverage_by_symbol": {}}
    for s in np.unique(ni):
        res["coverage_by_symbol"][P["symbols"][s]] = int((ni == s).sum())
    # internal test
    tr = ts <= ns.us(TRAIN_END)
    te = ts >= ns.us(TEST_START)
    out = {}
    for arm, Xa in (("ctrl", XC), ("treat", XT)):
        f, st, iso = _heads(Xa, Y, raw0, tr, ts)
        out[arm] = _apply(f, st, iso, Xa[te], raw0[te])
    Yt = Y[te].copy()
    for k, h in enumerate(D.H):
        Yt[ts[te] + h * ns.HOUR > ns.LABEL_END, k] = np.nan
    res["internal_test"] = _compare(out["treat"][0], out["ctrl"][0], out["treat"][1], out["ctrl"][1], Yt, ts[te])
    res["internal_test"]["n_hours_test"] = int(len(np.unique(ts[te])))
    # final fit on everything up to 2026-12-04 (labels complete), frozen for the forward record
    lab_ok = ts + ns.HOUR <= ns.LABEL_END
    for arm, Xa in (("ctrl", XC), ("treat", XT)):
        f, st, iso = _heads(Xa, Y, raw0, lab_ok, ts)
        torch.save({"states": [x.state for x in f], "n_in": Xa.shape[1], "mu": st.mu, "sd": st.sd, "iso_x": iso.x, "iso_y": iso.y,
                    "arm": arm, "inputs": "nnxq21+tierB7" + ("+tierC12" if arm == "treat" else ""), "tier_c": list(TIER_C),
                    "trained_through": str(np.datetime64(int(ts[lab_ok].max()), "us"))}, ns.mdir() / f"tierc_{arm}.pt")
    res["frozen"] = {"trained_rows": int(lab_ok.sum()), "files": ["tierc_ctrl.pt", "tierc_treat.pt"], "forward": [FWD_START.isoformat(), FWD_END.isoformat()]}
    (ns.outdir() / "tierc_results.json").write_text(json.dumps(ns._clean(res), indent=1), encoding="utf-8")
    print(json.dumps(ns._clean(res), indent=1)[:3000], flush=True)
    return res


# ------------------------------------------------------------------ forward scorer (run at the evaluation dates)


def _load_head(path):
    import torch

    ck = torch.load(path, weights_only=False)
    st = ns.Std.__new__(ns.Std)
    st.mu, st.sd = ck["mu"], ck["sd"]
    iso = nx.Iso.__new__(nx.Iso)
    if "iso_x" in ck:
        iso.x, iso.y = ck["iso_x"], ck["iso_y"]
    fits = [nx.Fit("res", s, {"n_in": ck["n_in"], "width": 32}, 0.0, 0) for s in ck["states"]] if "states" in ck else None
    return ck, st, iso, fits


def forward(record: bool = False) -> dict:
    """Score the frozen heads on origins >= 2026-12-05 with labels complete by the forward panel's as-of. Requires a
    forward panel (NNX_AS_OF set, nnx_data build run first). H-NNX-10/11 (Tier C, to 2027-01-31) and H-NNX-8/9 (Tier B,
    to 2027-02-28)."""
    import torch

    assert D._FWD, "set NNX_AS_OF and build the forward panel first"
    P = D.load_panel()
    ck = torch.load(ns.mdir() / "nnxq_2026-10-01.pt", weights_only=False)
    st = ns.Std.__new__(ns.Std)
    st.mu, st.sd = ck["mu"], ck["sd"]
    ti, ni = ns.all_rows(P)
    ts = P["ts"][ti]
    m = ts >= ns.us(FWD_START)
    ti, ni, ts = ti[m], ni[m], ts[m]
    X = st(ns.design(P, ti, ni))
    qN = np.mean([nx.predict(nx.Fit("qnet", s, {"n_in": ck["n_in"], "hidden": tuple(ck["cfg"]["hidden"])}, 0, 0), X) for s in ck["states"]], 0)
    Y = P["Z"][ti, ni].astype(np.float32)
    asof_us = int(D.AS_OF.timestamp() * 1e6)
    for k, h in enumerate(D.H):
        Y[ts + h * ns.HOUR > asof_us - 10 * 60 * 1_000_000, k] = np.nan
    raw0 = nx.raw_from_quantiles(qN).astype(np.float32)
    Q = qN.reshape(len(ti), -1)
    Bf = P["B"][ti, ni].astype(float)
    okB = np.all(np.isfinite(Bf[:, :6]), axis=1)
    res = {"as_of": D.AS_OF.isoformat(), "n_rows": int(len(ti))}
    # Tier B heads (frozen at the 2026-12 refit; 3 seeds per arm)
    preds = {}
    for arm in ("ctrl", "treat"):
        qs_ = []
        for sd in ns.SEEDS:
            h = torch.load(ns.mdir() / f"tierb_{arm}_s{sd}.pt", weights_only=False)
            stb = ns.Std.__new__(ns.Std)
            stb.mu, stb.sd = h["mu"], h["sd"]
            Xa = Q if arm == "ctrl" else np.c_[Q, Bf]
            f = nx.Fit("res", h["state"], {"n_in": Xa.shape[1], "width": 32}, 0, 0)
            qs_.append(nx.predict(f, stb(Xa[okB]), raw0[okB]))
        preds[arm] = np.mean(qs_, 0)
    mB = ts[okB] <= ns.us(FWD_END_B)
    pu = {}
    for a in preds:  # isotonic map frozen with the 2026-12 heads
        iz = torch.load(ns.mdir() / f"tierb_{a}_iso.pt", weights_only=False)
        iso = nx.Iso.__new__(nx.Iso)
        iso.x, iso.y = iz["iso_x"], iz["iso_y"]
        pu[a] = iso(ns._probs(preds[a])[0][:, 0])
    res["tierB"] = _compare(preds["treat"][mB], preds["ctrl"][mB], pu["treat"][mB], pu["ctrl"][mB], Y[okB][mB], ts[okB][mB], lag=5)
    # Tier C heads
    F = tier_c_features(P["symbols"].tolist(), D.AS_OF, start=FWD_START - timedelta(days=2))
    Xc, use = attach(P, ti, ni, F)
    use &= okB & (ts <= ns.us(FWD_END))
    out = {}
    for arm in ("ctrl", "treat"):
        ckh, sth, iso, fits = _load_head(ns.mdir() / f"tierc_{arm}.pt")
        Xa = np.c_[Q, Bf] if arm == "ctrl" else np.c_[Q, Bf, Xc]
        out[arm] = _apply(fits, sth, iso, Xa[use], raw0[use])
    res["tierC"] = _compare(out["treat"][0], out["ctrl"][0], out["treat"][1], out["ctrl"][1], Y[use], ts[use], lag=2)
    (ns.outdir() / f"forward_{D.AS_OF:%Y%m%d}.json").write_text(json.dumps(ns._clean(res), indent=1), encoding="utf-8")
    print(json.dumps(ns._clean(res), indent=1)[:3000])
    return res


if __name__ == "__main__":
    {"fit": fit, "forward": lambda: forward("--record" in sys.argv)}[sys.argv[1]]()
