"""SENT stage 0: H-SENT-1..5 (research/hypotheses.yaml, block SENT; the block header is the spec). Every test carries an
ECON gate card (econ-gate-v1). Research only: nothing here touches live code, orders or the desk contract.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.sent.gdelt          # features + stock targets
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.sent.study [--record]

Both segments are computed in one run (the holdout is read once); no variant is selected on either.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G
from ai_trader.research.sent import gdelt as S

AS_OF = datetime(2026, 12, 7, tzinfo=UTC)
CUTOFF = pd.Timestamp("2026-07-01")
LAST_STOCK = pd.Timestamp("2026-12-04")
SEED = 20261208
OUT = S.OUT
CARDS = OUT / "cards"
HYP = ["H-SENT-1", "H-SENT-2", "H-SENT-3", "H-SENT-4", "H-SENT-5"]
MECH = {
    "H-SENT-1": "Information arrival: liquidity providers and option sellers who price tomorrow's risk off trailing volatility (HAR) under-price days with pending news; they pay the volatility that the attention spike announces.",
    "H-SENT-2": "Risk-off de-leveraging: leveraged longs and carry holders are forced to reduce when conflict headlines rise; liquidation cascades and vol sellers who quote off trailing realised vol pay.",
    "H-SENT-3": "Limited attention: inattentive holders sell late after salient negative events; early sellers / short sellers are paid by them. If the market prices the news within the day, there is no drift.",
    "H-SENT-4": "If crowd mood leads short-term flows, the trend follower who enters against it pays the reversal; if prices already reflect the news, the filter only removes trades at random.",
    "H-SENT-5": "Market makers and vol sellers quoting off trailing realised vol under-price days with abnormal crypto news flow.",
}


def seg_of(d: pd.Timestamp) -> str:
    return "llm_in_sample" if d < CUTOFF else "clean_holdout"


def nw_t(x: np.ndarray, lag: int = 5) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(max(v, 1e-300) / n))


def p_lower(t: float) -> float:
    from scipy.stats import norm

    return float(norm.cdf(t)) if np.isfinite(t) else float("nan")


# ====================================================================== panels

def stock_panel() -> pd.DataFrame:
    """Rows (ticker, trading day T <= LAST_STOCK) with log RV_T, HAR terms, return and window-aggregated features."""
    t = pd.read_parquet(OUT / "stock_targets.parquet")
    fi = pd.read_parquet(OUT / "features_issuer.parquet")
    cal = np.array(sorted(t.loc[t["ticker"] == S.MARKET, "date"].unique()))
    cal = cal[cal <= np.datetime64(LAST_STOCK)]
    t = t[t["date"] <= LAST_STOCK].sort_values(["ticker", "date"])
    g = t.groupby("ticker")["log_rv"]
    t["har1"] = g.shift(1)
    t["har5"] = g.transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
    t["har22"] = g.transform(lambda s: s.shift(1).rolling(22, min_periods=22).mean())
    prev = pd.Series(cal[:-1], index=cal[1:])
    t["T_prev"] = t["date"].map(prev)
    rows = []
    fi = fi.set_index(["ticker", "date"]).sort_index()
    for tk, sub in t[t["ticker"] != S.MARKET].groupby("ticker"):
        if tk not in fi.index.get_level_values(0):
            continue
        f = fi.loc[tk]
        att, conf, neg = f["att_z"], f["conf_int"], f["neg_dir"]
        a_l, c_l = [], []
        for T, Tp in zip(sub["date"], sub["T_prev"], strict=True):
            if pd.isna(Tp):
                a_l.append(np.nan)
                c_l.append(np.nan)
                continue
            w = slice(Tp, T - pd.Timedelta(days=1))
            aw, cw = att.loc[w], conf.loc[w]
            a_l.append(aw.max() if aw.notna().any() else np.nan)
            c_l.append(cw.sum() if cw.notna().any() else np.nan)
        sub = sub.assign(att_z=a_l, conf_w=c_l)
        rows.append(sub)
    rows.append(t[t["ticker"] == S.MARKET].assign(att_z=np.nan, conf_w=np.nan))  # market proxy rows (event study only)
    p = pd.concat(rows, ignore_index=True)
    p["log_conf"] = np.log1p(p["conf_w"])
    p["seg"] = p["date"].map(seg_of)
    return p


def crypto_panel() -> pd.DataFrame:
    """Rows (symbol, UTC day D) with log RV_D, HAR(1, 7, 30), weekend flag and the market features of day D-1."""
    from ai_trader.storage.lake import Lake

    lake = Lake()
    try:
        lake.con.execute("SET memory_limit='350MB'")
    except Exception:  # noqa: BLE001
        pass
    mk = pd.read_parquet(OUT / "features_market.parquet")
    out = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        b = lake.bars(sym, "1h", AS_OF, start=datetime(2024, 6, 1, tzinfo=UTC)).select("event_ts", "close").to_pandas()
        b = b.sort_values("event_ts")
        b["r"] = np.log(b["close"]).diff()
        b["D"] = b["event_ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
        d = b.groupby("D").agg(rv=("r", lambda s: float((s**2).sum())), n=("r", "count")).reset_index()
        d = d[(d["n"] == 24) & (d["D"] < pd.Timestamp(AS_OF.date()))]
        d = d.set_index("D").reindex(pd.date_range(d["D"].min(), d["D"].max(), freq="D"))
        d["log_rv"] = np.log(np.maximum(d["rv"], 1e-10))
        s = d["log_rv"]
        d["har1"] = s.shift(1)
        d["har7"] = s.shift(1).rolling(7, min_periods=7).mean()
        d["har30"] = s.shift(1).rolling(30, min_periods=30).mean()
        d["weekend"] = np.asarray(d.index.dayofweek >= 5, dtype=float)
        d = d.reset_index().rename(columns={"index": "date"})
        d["feat_date"] = d["date"] - pd.Timedelta(days=1)
        d = d.merge(mk, left_on="feat_date", right_on="date", how="left", suffixes=("", "_f"))
        d["symbol"] = sym
        out.append(d)
    p = pd.concat(out, ignore_index=True)
    p["abs_tone_crypto"] = p["tone_crypto_surp"].abs()
    p["seg"] = p["date"].map(seg_of)
    return p


# ====================================================================== walk-forward QLIKE

def walk_forward(p: pd.DataFrame, base: list[str], extra: list[str], first: int = 120, every: int = 21) -> pd.DataFrame:
    """Expanding pooled OLS on log RV, refit every `every` dates after `first` dates; fit rows strictly before the
    forecast date. Returns per-row QLIKE of the base and the base + extra model."""
    cols = base + extra
    q = p.dropna(subset=["log_rv", *cols]).sort_values("date").reset_index(drop=True)
    dates = np.array(sorted(q["date"].unique()))
    res = []
    fit_b = fit_x = None
    last = -10**9
    for k, d in enumerate(dates):
        if k < first:
            continue
        if fit_b is None or k - last >= every:
            h = q[q["date"] < d]
            Xb = np.column_stack([np.ones(len(h)), h[base].to_numpy()])
            Xx = np.column_stack([Xb, h[extra].to_numpy()])
            y = h["log_rv"].to_numpy()
            bb, *_ = np.linalg.lstsq(Xb, y, rcond=None)
            bx, *_ = np.linalg.lstsq(Xx, y, rcond=None)
            fit_b = (bb, float(np.var(y - Xb @ bb)))
            fit_x = (bx, float(np.var(y - Xx @ bx)))
            last = k
        r = q[q["date"] == d]
        Xb = np.column_stack([np.ones(len(r)), r[base].to_numpy()])
        Xx = np.column_stack([Xb, r[extra].to_numpy()])
        rv = np.exp(r["log_rv"].to_numpy())
        Fb = np.exp(Xb @ fit_b[0] + fit_b[1] / 2)
        Fx = np.exp(Xx @ fit_x[0] + fit_x[1] / 2)
        ql = lambda F: rv / F - np.log(rv / F) - 1  # noqa: E731
        res.append(pd.DataFrame({"date": d, "q_base": ql(Fb), "q_x": ql(Fx)}))
    out = pd.concat(res, ignore_index=True)
    out["seg"] = out["date"].map(seg_of)
    return out


def dm(wf: pd.DataFrame, seg: str) -> dict:
    w = wf[wf["seg"] == seg]
    dd = (w["q_x"] - w["q_base"]).groupby(w["date"]).mean()
    t = nw_t(dd.to_numpy(), 5)
    return {"qlike_diff": float(dd.mean()), "rel": float(dd.mean() / w["q_base"].mean()) if len(w) else float("nan"),
            "dm_t": t, "dm_p": p_lower(t), "n_dates": int(len(dd)), "n_rows": int(len(w))}


# ====================================================================== gate helpers

def gate_vol(p: pd.DataFrame, feats: list[str], ctrls: list[str], group: str, hid: str, seg: str) -> dict:
    q = p[p["seg"] == seg].dropna(subset=["log_rv", *feats, *ctrls])
    tid = pd.factorize(q["date"], sort=True)[0]
    spec = G.GateSpec(name=f"{hid}:{seg}", horizon=1, step=1, expected_sign=1, target_kind="vol", family="SENT", hypothesis=hid,
                      mechanism=MECH[hid], n_trials=5, n_boot=499, n_placebo=299, seed=SEED)
    return G.predictive_gate(q["log_rv"].to_numpy(), q[feats].to_numpy(), spec, feature_names=feats, controls=q[ctrls].to_numpy(),
                             control_names=ctrls, dates=list(q["date"].dt.date), time_ids=tid, group_ids=q[group].to_numpy())


def vol_test(p: pd.DataFrame, feats: list[str], base: list[str], group: str, hid: str) -> dict:
    wf = walk_forward(p, base, feats)
    res = {"features": feats, "baseline": base, "segments": {}}
    for seg in ("llm_in_sample", "clean_holdout"):
        card = gate_vol(p, feats, base, group, hid, seg)
        res["segments"][seg] = {"card": card, "dm": dm(wf, seg), "beta": card.get("inference", {}).get("beta"),
                                "t_dk": card.get("inference", {}).get("t_nw"), "t_hh": card.get("inference", {}).get("t_hh"),
                                "p_gate": card.get("inference", {}).get("p_inference")}
    return res


# ====================================================================== H-SENT-3 event study

def market_model_cars(p: pd.DataFrame) -> pd.DataFrame:
    """Per (ticker, T): CAR(0,+1), CAR(0,+5) and AR(-1) with market-model parameters estimated on [T-250, T-11]."""
    m = p[p["ticker"] == S.MARKET][["date", "ret"]].rename(columns={"ret": "mret"})
    out = []
    for tk, sub in p[p["ticker"] != S.MARKET].groupby("ticker"):
        s = sub[["date", "ret"]].merge(m, on="date", how="left").sort_values("date").reset_index(drop=True)
        r, x = s["ret"].to_numpy(), s["mret"].to_numpy()
        ok = np.isfinite(r) & np.isfinite(x)
        rr, xx = np.where(ok, r, 0), np.where(ok, x, 0)
        c = lambda v: np.concatenate([[0.0], np.cumsum(v)])  # noqa: E731
        N, Sx, Sy, Sxx, Sxy = c(ok.astype(float)), c(xx), c(rr), c(xx * xx), c(xx * rr)
        n = len(s)
        alpha, beta = np.full(n, np.nan), np.full(n, np.nan)
        for t in range(n):
            a, b = t - 250, t - 10  # rows [t-250, t-11]
            if a < 0:
                continue
            nn = N[b] - N[a]
            if nn < 120:
                continue
            sx, sy, sxx, sxy = Sx[b] - Sx[a], Sy[b] - Sy[a], Sxx[b] - Sxx[a], Sxy[b] - Sxy[a]
            den = nn * sxx - sx * sx
            if den <= 0:
                continue
            beta[t] = (nn * sxy - sx * sy) / den
            alpha[t] = (sy - beta[t] * sx) / nn
        car5, car1, arm1 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        for t in range(1, n - 5):
            if not np.isfinite(beta[t]):
                continue
            ar = r[t: t + 6] - alpha[t] - beta[t] * x[t: t + 6]
            if np.all(np.isfinite(ar)):
                car5[t] = ar.sum()
                car1[t] = ar[:2].sum()
            v = r[t - 1] - alpha[t] - beta[t] * x[t - 1]
            arm1[t] = v if np.isfinite(v) else np.nan
        out.append(pd.DataFrame({"ticker": tk, "date": s["date"], "car5": car5, "car1": car1, "ar_m1": arm1}))
    return pd.concat(out, ignore_index=True)


def events(fi: pd.DataFrame, cal: np.ndarray) -> pd.DataFrame:
    e = fi[(fi["neg_dir"] >= fi["neg_dir_q95"]) & (fi["neg_n"] >= 2) & (fi["tone_surp"] < 0)].copy()
    idx = np.searchsorted(cal, e["date"].to_numpy(dtype="datetime64[ns]"), side="right")
    e = e[idx < len(cal)]
    e["T_idx"] = idx[idx < len(cal)]
    e["T"] = cal[e["T_idx"].to_numpy()]
    e = e.sort_values(["ticker", "T_idx"]).drop_duplicates(["ticker", "T_idx"])
    keep = []
    for _, g in e.groupby("ticker"):
        last = -10**9
        for i, ti in zip(g.index, g["T_idx"], strict=True):
            if ti - last > 5:
                keep.append(i)
                last = ti
    return e.loc[keep]


def clustered_mean(v: np.ndarray, cl: np.ndarray) -> tuple[float, float, int]:
    m = v.mean()
    s = pd.Series(v - m).groupby(cl).sum().to_numpy()
    se = math.sqrt((s**2).sum()) / len(v)
    return float(m), float(m / se) if se > 0 else float("nan"), int(len(v))


def event_study(p: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    fi = pd.read_parquet(OUT / "features_issuer.parquet")
    cal = pd.to_datetime(np.array(sorted(p.loc[p["ticker"] == S.MARKET, "date"].unique()))).to_numpy(dtype="datetime64[ns]")
    cars = market_model_cars(p)
    ev = events(fi, cal).merge(cars, left_on=["ticker", "T"], right_on=["ticker", "date"], how="left", suffixes=("", "_c"))
    ev = ev[np.isfinite(ev["car5"])]
    ev["seg"] = pd.to_datetime(ev["T"]).map(seg_of)
    cars["seg"] = cars["date"].map(seg_of)
    cal_idx = {d: i for i, d in enumerate(pd.to_datetime(cal))}
    res = {"n_raw_events": int(len(ev)), "segments": {}}
    for seg in ("llm_in_sample", "clean_holdout"):
        e = ev[ev["seg"] == seg]
        if len(e) < 5:
            res["segments"][seg] = {"n": int(len(e)), "skip": "fewer than 5 events"}
            continue
        m5, t5, n = clustered_mean(e["car5"].to_numpy(), e["T"].to_numpy())
        m1, t1, _ = clustered_mean(e["car1"].to_numpy(), e["T"].to_numpy())
        mm1 = float(np.nanmean(e["ar_m1"]))
        # placebo: pseudo events, same tickers and counts, same segment, away from real events (+-10 trading days)
        pool = {}
        for tk, g in e.groupby("ticker"):
            c = cars[(cars["ticker"] == tk) & (cars["seg"] == seg) & np.isfinite(cars["car5"])]
            ci = c["date"].map(cal_idx).to_numpy()
            real = np.array([cal_idx[pd.Timestamp(x)] for x in ev[ev["ticker"] == tk]["T"]])
            far = np.all(np.abs(ci[:, None] - real[None, :]) > 10, axis=1) if len(real) else np.ones(len(ci), bool)
            pool[tk] = (c["car5"].to_numpy()[far], len(g))
        draws = []
        for _ in range(2000):
            vals = [rng.choice(v, k, replace=len(v) < k) for v, k in pool.values() if len(v)]
            draws.append(np.concatenate(vals).mean())
        draws = np.array(draws)
        p_plac = float((1 + (draws <= m5).sum()) / (1 + len(draws)))
        res["segments"][seg] = {"n": n, "n_tickers": int(e["ticker"].nunique()), "n_clusters": int(e["T"].nunique()),
                                "car5_mean": m5, "car5_t": t5, "car5_p": p_lower(t5), "car1_mean": m1, "car1_t": t1, "car1_p": p_lower(t1),
                                "ar_m1_mean_contemporaneous": mm1, "placebo_p": p_plac, "placebo_mean": float(draws.mean()),
                                "placebo_sd": float(draws.std()), "by_ticker": e.groupby("ticker").size().to_dict()}
        # gate card: panel regression of the 6-day forward abnormal return on the event dummy
        c = cars[(cars["seg"] == seg) & np.isfinite(cars["car5"])].copy()
        key = set(zip(e["ticker"], pd.to_datetime(e["T"]), strict=True))
        c["ev"] = [1.0 if (a, b) in key else 0.0 for a, b in zip(c["ticker"], c["date"], strict=True)]
        spec = G.GateSpec(name=f"H-SENT-3:{seg}", horizon=6, step=1, expected_sign=-1, target_kind="return", family="SENT",
                          hypothesis="H-SENT-3", mechanism=MECH["H-SENT-3"], n_trials=5, n_boot=499, n_placebo=299, seed=SEED)
        res["segments"][seg]["card"] = G.predictive_gate(c["car5"].to_numpy(), c[["ev"]].to_numpy(), spec, feature_names=["event"],
                                                         dates=list(c["date"].dt.date), time_ids=pd.factorize(c["date"], sort=True)[0],
                                                         group_ids=c["ticker"].to_numpy())
    return res


# ====================================================================== H-SENT-4 meta-label for spec A

def meta_label() -> dict:
    import glob

    rng = np.random.default_rng(SEED)
    tr = pd.concat([pd.read_parquet(f) for f in glob.glob(str(S.ROOT / "data" / "research" / "port" / "build" / "trades_*.parquet"))])
    tr = tr[tr["unit"] == "zoo_ensemble"].copy()
    mk = pd.read_parquet(OUT / "features_market.parquet")[["date", "tone_crypto_surp"]]
    tr["d_e"] = tr["entry_ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    tr["feat_date"] = tr["d_e"] - pd.Timedelta(days=1)
    tr = tr.merge(mk, left_on="feat_date", right_on="date", how="inner")
    tr = tr[np.isfinite(tr["tone_crypto_surp"]) & np.isfinite(tr["r_net"])]
    tr["aligned"] = tr["side"] * tr["tone_crypto_surp"]
    tr["seg"] = tr["d_e"].map(seg_of)
    tr["hold_days"] = (tr["exit_ts"] - tr["entry_ts"]).dt.total_seconds() / 86400
    res = {"segments": {}}
    for seg in ("llm_in_sample", "clean_holdout"):
        t = tr[tr["seg"] == seg].reset_index(drop=True)
        if len(t) < 20:
            res["segments"][seg] = {"n": int(len(t)), "skip": "fewer than 20 trades"}
            continue
        keep = t["aligned"] > -1.5
        delta = float(t.loc[keep, "r_net"].mean() - t["r_net"].mean())
        days = pd.date_range(t["d_e"].min(), t["d_e"].max(), freq="D")
        di = {d: i for i, d in enumerate(days)}
        tday = t["d_e"].map(di).to_numpy()
        by_day = [np.where(tday == i)[0] for i in range(len(days))]
        nb, blk = len(days), 10
        ds = []
        for _ in range(2000):
            starts = rng.integers(0, nb, int(math.ceil(nb / blk)))
            sel = np.concatenate([by_day[(s + k) % nb] for s in starts for k in range(blk)])
            if len(sel) < 10:
                continue
            rr, kk = t["r_net"].to_numpy()[sel], keep.to_numpy()[sel]
            if kk.sum() == 0:
                continue
            ds.append(rr[kk].mean() - rr.mean())
        ds = np.array(ds)
        p_boot = float((ds <= 0).mean())
        spec = G.GateSpec(name=f"H-SENT-4:{seg}", horizon=max(int(round(t["hold_days"].median())), 1), step=1, expected_sign=1,
                          target_kind="return", family="SENT", hypothesis="H-SENT-4", mechanism=MECH["H-SENT-4"], n_trials=5,
                          n_boot=499, n_placebo=299, seed=SEED)
        card = G.predictive_gate(t["r_net"].to_numpy(), t[["aligned"]].to_numpy(), spec, feature_names=["aligned_tone"],
                                 dates=list(t["d_e"].dt.date), time_ids=t["d_e"].map(di).to_numpy(), group_ids=t["symbol"].to_numpy())
        res["segments"][seg] = {"n": int(len(t)), "n_dropped": int((~keep).sum()), "mean_r_all": float(t["r_net"].mean()),
                                "mean_r_kept": float(t.loc[keep, "r_net"].mean()), "mean_r_dropped": float(t.loc[~keep, "r_net"].mean()) if (~keep).any() else None,
                                "delta": delta, "p_boot": p_boot, "boot_ci": [float(np.quantile(ds, 0.025)), float(np.quantile(ds, 0.975))],
                                "median_hold_days": float(t["hold_days"].median()), "card": card}
    return res


# ====================================================================== verdicts

def _vol_primary(r: dict, seg: str) -> tuple[float, float, float]:
    s = r["segments"][seg]
    beta, p_gate, dmp, diff = s["beta"], s["p_gate"], s["dm"]["dm_p"], s["dm"]["qlike_diff"]
    if seg == "llm_in_sample":
        return float(np.nanmax([p_gate, dmp])), beta, diff
    return dmp, beta, diff


def run(record: bool = False) -> dict:
    sp = stock_panel()
    cp = crypto_panel()
    res: dict = {"as_of": AS_OF.isoformat(), "gate": G.GATE_VERSION}
    res["H-SENT-1"] = vol_test(sp, ["att_z", "log_conf"], ["har1", "har5", "har22"], "ticker", "H-SENT-1")
    res["H-SENT-2"] = vol_test(cp, ["gri_GLOBAL"], ["har1", "har7", "har30", "weekend"], "symbol", "H-SENT-2")
    res["H-SENT-2"]["secondary"] = {}
    for r in ("US", "CN", "EU"):
        sec = vol_test(cp, [f"gri_{r}"], ["har1", "har7", "har30", "weekend"], "symbol", "H-SENT-2")
        res["H-SENT-2"]["secondary"][r] = {sg: {"beta": v["beta"], "t_dk": v["t_dk"], "dm": v["dm"]} for sg, v in sec["segments"].items()}
    res["H-SENT-5"] = vol_test(cp, ["att_crypto", "abs_tone_crypto"], ["har1", "har7", "har30", "weekend"], "symbol", "H-SENT-5")
    res["H-SENT-3"] = event_study(sp)
    res["H-SENT-4"] = meta_label()

    # primary p per hypothesis and segment; Holm within SENT per segment
    prim: dict = {seg: {} for seg in ("llm_in_sample", "clean_holdout")}
    for seg in prim:
        for h in ("H-SENT-1", "H-SENT-2", "H-SENT-5"):
            prim[seg][h] = _vol_primary(res[h], seg)[0]
        s3 = res["H-SENT-3"]["segments"].get(seg, {})
        prim[seg]["H-SENT-3"] = (float(np.nanmax([s3.get("car5_p", np.nan), s3.get("placebo_p", np.nan)])) if seg == "llm_in_sample"
                                 else s3.get("car5_p", float("nan")))
        prim[seg]["H-SENT-4"] = res["H-SENT-4"]["segments"].get(seg, {}).get("p_boot", float("nan"))
    holm = {seg: G.holm(v) for seg, v in prim.items()}
    res["primary_p"], res["holm"] = prim, holm
    # gate family finalisation (Holm on the gate's own p_inference) per segment
    for seg in prim:
        fam = {}
        for h in ("H-SENT-1", "H-SENT-2", "H-SENT-5"):
            fam[h] = res[h]["segments"][seg]["card"]
        for h, key in (("H-SENT-3", "H-SENT-3"), ("H-SENT-4", "H-SENT-4")):
            c = res[key]["segments"].get(seg, {}).get("card")
            if c:
                fam[h] = c
        G.finalize_family(fam)
    res["verdicts"] = verdicts(res)
    _write(res)
    if record:
        record_all(res)
    return res


def verdicts(res: dict) -> dict:
    out = {}
    hi, ho = res["holm"]["llm_in_sample"], res["holm"]["clean_holdout"]
    for h in HYP:
        card_is = _card(res, h, "llm_in_sample")
        gate_ok = card_is is not None and card_is.get("verdict") != "fail"
        if h in ("H-SENT-1", "H-SENT-2", "H-SENT-5"):
            s_is, s_ho = res[h]["segments"]["llm_in_sample"], res[h]["segments"]["clean_holdout"]
            wrong_is = (s_is["beta"] is None or s_is["beta"] <= 0) or s_is["dm"]["qlike_diff"] >= 0
            is_pass = (not wrong_is) and hi[h] < 0.05 and gate_ok
            wrong_ho = s_ho["dm"]["qlike_diff"] >= 0
            ho_pass = (not wrong_ho) and ho[h] < 0.05
        elif h == "H-SENT-3":
            s_is, s_ho = res[h]["segments"].get("llm_in_sample", {}), res[h]["segments"].get("clean_holdout", {})
            wrong_is = s_is.get("car5_mean", 0) >= 0
            is_pass = (not wrong_is) and hi[h] < 0.05 and gate_ok
            wrong_ho = s_ho.get("car5_mean", 0) >= 0
            ho_pass = (not wrong_ho) and ho[h] < 0.05
        else:
            s_is, s_ho = res[h]["segments"].get("llm_in_sample", {}), res[h]["segments"].get("clean_holdout", {})
            wrong_is = s_is.get("delta", 0) <= 0
            is_pass = (not wrong_is) and hi[h] < 0.05 and gate_ok
            wrong_ho = s_ho.get("delta", 0) <= 0
            ho_pass = (not wrong_ho) and ho[h] < 0.05
        v_is = "contradicts" if wrong_is else "supports" if is_pass else "inconclusive"
        v_ho = "contradicts" if wrong_ho else "supports" if (is_pass and ho_pass) else "inconclusive"
        out[h] = {"llm_in_sample": v_is, "clean_holdout": v_ho, "gate_is": card_is.get("verdict") if card_is else None}
    return out


def _card(res: dict, h: str, seg: str) -> dict | None:
    return res[h]["segments"].get(seg, {}).get("card")


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "card"}
    return o


def _write(res: dict) -> None:
    CARDS.mkdir(parents=True, exist_ok=True)
    for h in HYP:
        for seg in ("llm_in_sample", "clean_holdout"):
            c = _card(res, h, seg)
            if c:
                G.write_card(c, CARDS / f"{h}_{seg}.json")
    (OUT / "results.json").write_text(json.dumps(G._clean(_strip(res)), indent=1, default=str), encoding="utf-8")


def _metrics(res: dict, h: str, seg: str) -> dict:
    s = _strip(res[h]["segments"].get(seg, {}))
    c = _card(res, h, seg) or {}
    m = {**s, "primary_p": res["primary_p"][seg][h], "holm_p": res["holm"][seg][h], "gate_verdict": c.get("verdict"),
         "gate_checks": c.get("checks"), "gate_card": f"data/research/sent/cards/{h}_{seg}.json"}
    if h == "H-SENT-2":
        m["secondary"] = {r: v.get(seg) for r, v in res[h]["secondary"].items()}
    return G._clean(m)


def record_all(res: dict) -> None:
    from ai_trader.research.hypotheses import record

    for h in HYP:
        for seg in ("llm_in_sample", "clean_holdout"):
            record(h, seg, res["verdicts"][h][seg], _metrics(res, h, seg),
                   data="STOCK SCANNER GDELT (event_daily_agg, gdelt_event_labels salience>=1000, prices_daily; read-only) + lake 1h BTC/ETH + PORT spec A trades; as_of 2026-12-07",
                   note="SENT stage 0, econ-gate-v1 card attached; Holm within SENT per segment; holdout read once in the same run as in-sample")


def record_from_disk() -> dict:
    """Record the rows of the last run from data/research/sent/results.json + cards (no recomputation)."""
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    for h in HYP:
        for seg in ("llm_in_sample", "clean_holdout"):
            f = CARDS / f"{h}_{seg}.json"
            if f.is_file() and seg in res[h]["segments"]:
                res[h]["segments"][seg]["card"] = json.loads(f.read_text(encoding="utf-8"))
    record_all(res)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--record-from-disk", action="store_true")
    a = ap.parse_args(argv)
    if a.record_from_disk:
        res = record_from_disk()
        print({h: res["verdicts"][h] for h in HYP})
        return
    res = run(record=a.record)
    for h in HYP:
        print(h, res["verdicts"][h], "| p", {k: round(v[h], 4) if v[h] == v[h] else None for k, v in res["primary_p"].items()},
              "| holm", {k: round(v[h], 4) if v[h] == v[h] else None for k, v in res["holm"].items()})
        for seg in ("llm_in_sample", "clean_holdout"):
            c = _card(res, h, seg)
            if c:
                print("   ", G.summary_line(c))


if __name__ == "__main__":
    main()
