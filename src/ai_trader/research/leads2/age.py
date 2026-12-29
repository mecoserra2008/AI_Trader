"""H-L2-AGE-RV and H-L2-AGE-B (block LEADS2): on Binance young perps (bn1h) listed 2021-02 .. 2024-11 (before LIFE's
window; bases in LIFE's young sample excluded), does a listing-age prior beat an AGE-FREE shrinkage baseline?

The code follows life.young.life5 / life9 (H-LIFE-5 / -9) line by line where the registration says "H-LIFE-5's blend" or
"H-LIFE-9's model", and adds the age-free baselines. Registered: research/hypotheses_pending/LEADS2.yaml.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name leads2_age -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads2.age
        -> data/research/leads2/age.json, age_rv_rows.parquet, age_beta_rows.parquet
"""

from __future__ import annotations

import gc
import json
import sys

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.leads2 import common as C

BN1H = C.ROOT / "data" / "research" / "casclong" / "bn1h"
BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"
H1 = C.H1_MS
DAY = C.DAY_MS
H4 = 4 * H1
IS_L0 = C.ms(2021, 2, 1)
IS_L1 = C.ms(2024, 12, 1) - 1          # first bar <= 2024-11-30 23:59:59
HO_L0 = C.ms(2026, 7, 1)
YOUNG_L0_LIFE = C.ms(2024, 12, 8)      # life.common.YOUNG_L0
S1_END = C.ms(2024, 12, 8)             # sensitivity S1: target windows end on or before this
BUCKETS = ((3, 7), (8, 14), (15, 30), (31, 60), (61, 90))
LAM = 0.94


def _base(sym: str) -> str:
    from ai_trader.research.life.data import _base as b

    return b(sym)


def mondays(lo: int, hi: int) -> np.ndarray:
    d0 = -(-lo // DAY)
    wd = (d0 + 3) % 7
    first = d0 + ((7 - wd) % 7)
    return np.arange(first, hi // DAY + 1, 7, dtype=np.int64) * DAY


def hourly(sym: str, cut: int | None = None) -> pl.DataFrame:
    h = pl.read_parquet(BN1H / f"{sym}.parquet", columns=["ts", "high", "low", "close", "qv"]).sort("ts")
    if cut is not None:
        h = h.filter(pl.col("ts") + H1 <= cut)       # bars known by `cut`
    return h


def per_symbol(h: pl.DataFrame) -> dict:
    """Daily RV (sum of squared consecutive 1h log returns), valid-hour counts, daily qv; 4h boundary log returns
    (life.young.per_symbol)."""
    ts = h["ts"].to_numpy()
    c = h["close"].to_numpy().astype(float)
    lc = np.log(np.where(c > 0, c, np.nan))
    r = np.full(len(ts), np.nan)
    if len(ts) > 1:
        ok = np.diff(ts) == H1
        r[1:][ok] = np.diff(lc)[ok]
    day = ts // DAY
    ud, inv = np.unique(day, return_inverse=True)
    fin = np.isfinite(r)
    rv = np.bincount(inv, weights=np.where(fin, r * r, 0.0), minlength=len(ud))
    nh = np.bincount(inv, weights=fin.astype(float), minlength=len(ud))
    qv = np.bincount(inv, weights=h["qv"].to_numpy().astype(float), minlength=len(ud))
    bnd = ts + H1
    k = (bnd % H4) == 0
    bt, bc = bnd[k], lc[k]
    r4 = np.full(len(bt), np.nan)
    if len(bt) > 1:
        ok4 = np.diff(bt) == H4
        r4[1:][ok4] = np.diff(bc)[ok4]
    return {"first_ts": int(ts[0]) if len(ts) else None, "days": ud.astype(np.int64), "rv": rv, "nh": nh, "qv": qv,
            "b4": bt.astype(np.int64), "r4": r4}


def life_bases() -> set[str]:
    """Bases of LIFE's young by1h listings (first bar >= 2024-12-08): a superset of LIFE's young sample."""
    out = set()
    for p in BY1H.glob("*.parquet"):
        t0 = pl.read_parquet(p, columns=["ts"])["ts"].min()
        if t0 is not None and int(t0) >= YOUNG_L0_LIFE:
            out.add(_base(p.stem))
    return out


def samples() -> dict:
    lb = life_bases()
    syms = sorted(p.stem for p in BN1H.glob("*.parquet"))
    first = {s: int(pl.read_parquet(BN1H / f"{s}.parquet", columns=["ts"])["ts"].min()) for s in syms}
    is_set = sorted(s for s in syms if IS_L0 <= first[s] <= IS_L1 and _base(s) not in lb)
    ho_set = sorted(s for s in syms if first[s] >= HO_L0 and _base(s) not in lb)
    excl = sorted(s for s in syms if (IS_L0 <= first[s] <= IS_L1 or first[s] >= HO_L0) and _base(s) in lb)
    return {"syms": syms, "first": first, "is": is_set, "ho": ho_set, "excluded_life_base": excl, "n_life_bases": len(lb)}


def load_all() -> tuple[dict, dict]:
    S = samples()
    data = {}
    for s in S["syms"]:
        data[s] = per_symbol(hourly(s))
    gc.collect()
    return data, S


def _rv_window(d: dict, lo_day: int, hi_day: int) -> tuple[float, float]:
    k = (d["days"] >= lo_day) & (d["days"] < hi_day)
    return float(d["rv"][k].sum()), float(d["nh"][k].sum())


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return b, float(e @ e / max(len(y) - X.shape[1], 1))


def qlike(rv, f):
    x = np.asarray(rv, float) / np.asarray(f, float)
    return x - np.log(x) - 1.0


def _har_x(days, rv, valid, td):
    k = valid & (days < td)
    if k.sum() < 25:
        return None
    dd, vv = days[k], rv[k]
    if dd[-1] < td - 3:
        return None
    last = vv[-1]
    w7 = vv[dd >= td - 7]
    w30 = vv[dd >= td - 30]
    if last <= 0 or len(w7) < 3 or len(w30) < 15:
        return None
    return (np.log(last), np.log(max(w7.mean(), 1e-12)), np.log(max(w30.mean(), 1e-12)))


def _bucket(a: float) -> int:
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= a <= hi + 0.999:
            return i
    return -1


def rv_features(d: dict, L: int, t: int) -> dict | None:
    """Features of a young coin at origin t from bars with day < t (age, own EWMA forecast, HAR inputs, ln turnover)."""
    td = t // DAY
    a = (t - L) / DAY
    days, rv, nh = d["days"], d["rv"], d["nh"]
    valid = (nh >= 20) & (days < td) & (days > L // DAY)
    if valid.sum() < 1:
        return None
    ew = None
    for v in rv[valid]:
        ew = v if ew is None else LAM * ew + (1 - LAM) * v
    kq = (days < td) & (days >= max(td - 7, L // DAY))
    mt = float(np.median(d["qv"][kq])) if kq.any() else np.nan
    xh = _har_x(days, rv, (nh >= 20), td) if a >= 30 else None
    return {"a": a, "fE": 7 * ew, "xh": xh, "lt": np.log(max(mt, 1.0)) if np.isfinite(mt) else np.nan}


# ------------------------------------------------------------------------------------------------------------ RV
def rv_study(data: dict, S: dict) -> pd.DataFrame:
    first = S["first"]
    young = {s: first[s] for s in S["is"] + S["ho"]}
    seg_of = {**{s: "llm_in_sample" for s in S["is"]}, **{s: "clean_holdout" for s in S["ho"]}}
    btc = data["BTCUSDT"]
    origins = mondays(C.ms(2021, 2, 8), C.ms(2026, 12, 7))
    har = []
    for s, d in data.items():
        if s == "BTCUSDT":
            continue
        L = first[s]
        days, rv, nh = d["days"], d["rv"], d["nh"]
        valid = nh >= 20
        for t in origins:
            if (t - L) / DAY <= 180:
                continue
            td = t // DAY
            x = _har_x(days, rv, valid, td)
            if x is None:
                continue
            tgt, n = _rv_window(d, td, td + 7)
            if n < 150:
                continue
            har.append((int(t), *x, np.log(tgt * 168 / n / 7)))
    har = np.array(har) if har else np.zeros((0, 5))
    rows, past = [], []
    for t in origins:
        td = t // DAY
        bt, bn = _rv_window(btc, td - 7, td)
        lbtc = np.log(max(bt * 168 / max(bn, 1) / 7, 1e-12)) if bn >= 100 else np.nan
        cand = []
        for s, L in young.items():
            a = (t - L) / DAY
            if a < 3 or a > 90:
                continue
            f = rv_features(data[s], L, t)
            if f is None:
                continue
            tgt, n = _rv_window(data[s], td, td + 7)
            rv7 = tgt * 168 / n if n >= 150 else np.nan
            cand.append((s, f, rv7))
        if not cand:
            continue
        hr = har[har[:, 0] <= t - 7 * DAY] if len(har) else har
        hb = _ols(np.c_[np.ones(len(hr)), hr[:, 1:4]], hr[:, 4]) if len(hr) >= 50 else None
        pr = [p for p in past if p["t"] <= t - 7 * DAY]
        pb = qb = None
        if len(pr) >= 100 and np.isfinite(lbtc):
            Xp = np.array([[1.0, np.log(p["a"]), p["lt"], p["lbtc"]] for p in pr])
            yp = np.array([p["lrv"] - np.log(7) for p in pr])
            okp = np.all(np.isfinite(Xp), axis=1) & np.isfinite(yp)
            if okp.sum() >= 50:
                pb = _ols(Xp[okp], yp[okp])
                qb = _ols(Xp[okp][:, [0, 2, 3]], yp[okp])
        wb = {}
        for bk in range(len(BUCKETS)):
            pe = [p for p in pr if _bucket(p["a"]) == bk and np.isfinite(p.get("fP", np.nan)) and np.isfinite(p["rv7"])]
            if len(pe) >= 30:
                vb = np.var([np.log(p["rv7"] / p["fB"]) for p in pe], ddof=1)
                vp = np.var([np.log(p["rv7"] / p["fP"]) for p in pe], ddof=1)
                wb[bk] = vb / (vb + vp)
        pq = [p for p in pr if np.isfinite(p.get("fQ", np.nan)) and np.isfinite(p["rv7"])]
        if len(pq) >= 30:
            vb = np.var([np.log(p["rv7"] / p["fB"]) for p in pq], ddof=1)
            vq = np.var([np.log(p["rv7"] / p["fQ"]) for p in pq], ddof=1)
            w0 = vb / (vb + vq)
        else:
            w0 = 0.5
        for s, f, rv7 in cand:
            a, lt = f["a"], f["lt"]
            if a >= 30 and f["xh"] is not None and hb is not None:
                fB, kind = 7 * np.exp(np.array([1.0, *f["xh"]]) @ hb[0] + hb[1] / 2), "har"
            else:
                fB, kind = f["fE"], "ewma"
            fP = fQ = np.nan
            if pb is not None and np.isfinite(lt):
                fP = 7 * np.exp(np.array([1.0, np.log(a), lt, lbtc]) @ pb[0] + pb[1] / 2)
                fQ = 7 * np.exp(np.array([1.0, lt, lbtc]) @ qb[0] + qb[1] / 2)
            rec = {"t": int(t), "sym": s, "seg": seg_of[s], "L": int(young[s]), "a": a, "fB": fB, "fE": f["fE"], "fP": fP, "fQ": fQ,
                   "kind": kind, "rv7": rv7, "lt": lt, "lbtc": lbtc}
            if np.isfinite(fP) and fB > 0:
                w = wb.get(_bucket(a), 0.5)
                rec.update(w=w, fA=float(np.exp(w * np.log(fP) + (1 - w) * np.log(fB))),
                           w0=w0, fS=float(np.exp(w0 * np.log(fQ) + (1 - w0) * np.log(fB))))
            rows.append(rec)
            if np.isfinite(rv7) and rv7 > 0:
                past.append({**rec, "lrv": np.log(rv7)})
    return pd.DataFrame(rows)


def rv_eval(R: pd.DataFrame) -> dict:
    sc = R[np.isfinite(R["rv7"]) & (R["rv7"] > 0) & R["fA"].notna() & R["fS"].notna()].copy()
    for c in ("fA", "fS", "fB", "fP", "fQ", "fE"):
        sc["q" + c[1:]] = qlike(sc["rv7"], sc[c])
    out = {"young_rows": int(len(R)), "scored_rows": int(len(sc))}

    def block(ss: pd.DataFrame, min_coins: int = 1) -> dict:
        g = ss.groupby("t").filter(lambda x: len(x) >= min_coins).groupby("t")
        d = (g["qS"].mean() - g["qA"].mean())
        dB = (g["qB"].mean() - g["qA"].mean())
        return {"dm": C.dm(d.to_numpy(), 2), "weeks": int(len(d)), "coin_weeks": int(g.size().sum()) if len(d) else 0,
                "coins": int(ss["sym"].nunique()),
                "mean_qlike": {k: float(ss[k].mean()) if len(ss) else None for k in ("qA", "qS", "qB", "qP", "qQ", "qE")},
                "info_vs_own_dm": C.dm(dB.to_numpy(), 2), "mean_w": float(ss["w"].mean()) if len(ss) else None,
                "mean_w0": float(ss["w0"].mean()) if len(ss) else None, "share_har": float((ss["kind"] == "har").mean()) if len(ss) else None}

    for seg in ("llm_in_sample", "clean_holdout"):
        ss = sc[sc["seg"] == seg]
        out[seg] = block(ss)
        if seg == "llm_in_sample":
            out[seg]["cohort_A"] = block(ss[ss["L"] < C.ms(2024, 1, 1)])
            out[seg]["cohort_B"] = block(ss[ss["L"] >= C.ms(2024, 1, 1)])
            out[seg]["S1_targets_before_2024-12-08"] = block(ss[ss["t"] + 7 * DAY <= S1_END])
            out[seg]["S2_min3_coins"] = block(ss, 3)
    return out


# ------------------------------------------------------------------------------------------------------------ beta
def _beta(bs, rs, ref):
    x = np.array([ref.get(b, np.nan) for b in bs])
    ok = np.isfinite(x) & np.isfinite(rs)
    if ok.sum() < 2:
        return np.nan, 0
    xx, yy = x[ok], rs[ok]
    v = np.var(xx)
    if v <= 0:
        return np.nan, int(ok.sum())
    return float(np.mean((xx - xx.mean()) * (yy - yy.mean())) / v), int(ok.sum())


def beta_features(d: dict, L: int, t: int, bmap: dict) -> dict | None:
    kp = (d["b4"] > max(t - 30 * DAY, L)) & (d["b4"] <= t)
    bp, npp = _beta(d["b4"][kp], d["r4"][kp], bmap)
    kq = (d["days"] < t // DAY) & (d["days"] >= t // DAY - 30)
    mt = float(np.median(d["qv"][kq])) if kq.any() else np.nan
    if npp < 42 or not np.isfinite(bp):
        return None
    return {"a": (t - L) / DAY, "b_roll": bp, "lt": np.log(max(mt, 1.0))}


def beta_study(data: dict, S: dict) -> pd.DataFrame:
    first = S["first"]
    btc = data["BTCUSDT"]
    bmap = dict(zip(btc["b4"].tolist(), btc["r4"].tolist()))
    young = {s: first[s] for s in S["is"] + S["ho"]}
    seg_of = {**{s: "llm_in_sample" for s in S["is"]}, **{s: "clean_holdout" for s in S["ho"]}}
    origins = mondays(C.ms(2021, 2, 8), C.ms(2026, 11, 16))
    rows = []
    for t in origins:
        for s, L in young.items():
            a = (t - L) / DAY
            if a < 7 or a > 180:
                continue
            d = data[s]
            f = beta_features(d, L, t, bmap)
            if f is None:
                continue
            kf = (d["b4"] > t) & (d["b4"] <= t + 30 * DAY)
            bf, nf = _beta(d["b4"][kf], d["r4"][kf], bmap)
            rows.append({"t": int(t), "sym": s, "seg": seg_of[s], "L": int(L), **f, "b_next": bf if nf >= 150 else np.nan})
    R = pd.DataFrame(rows)
    R["la"] = np.log(R["a"])
    preds = []
    for t in np.sort(R["t"].unique()):
        tr = R[(R["t"] + 30 * DAY <= t) & R["b_next"].notna()]
        te = R[R["t"] == t]
        if len(tr) < 200:
            continue
        Xa = np.c_[np.ones(len(tr)), tr["b_roll"], tr["la"], tr["lt"], tr["la"] * tr["b_roll"]]
        ba, _ = _ols(Xa, tr["b_next"].to_numpy())
        Xs = np.c_[np.ones(len(tr)), tr["b_roll"], tr["lt"]]
        bs, _ = _ols(Xs, tr["b_next"].to_numpy())
        Ta = np.c_[np.ones(len(te)), te["b_roll"], te["la"], te["lt"], te["la"] * te["b_roll"]]
        Ts = np.c_[np.ones(len(te)), te["b_roll"], te["lt"]]
        preds.append(te.assign(b_age=Ta @ ba, b_shr=Ts @ bs, c_lnage=ba[2], slope_shr=bs[1]))
    Q = pd.concat(preds, ignore_index=True) if preds else R.iloc[0:0]
    return Q


def beta_eval(Q: pd.DataFrame) -> dict:
    Q = Q[Q["b_next"].notna()].copy()
    Q["se_roll"] = (Q["b_next"] - Q["b_roll"]) ** 2
    Q["se_age"] = (Q["b_next"] - Q["b_age"]) ** 2
    Q["se_shr"] = (Q["b_next"] - Q["b_shr"]) ** 2
    out = {"scored_rows": int(len(Q))}

    def block(ss: pd.DataFrame, min_coins: int = 1) -> dict:
        g = ss.groupby("t").filter(lambda x: len(x) >= min_coins).groupby("t")
        d = g["se_shr"].mean() - g["se_age"].mean()
        dr = g["se_roll"].mean() - g["se_age"].mean()
        return {"dm": C.dm(d.to_numpy(), 5), "weeks": int(len(d)), "coin_weeks": int(g.size().sum()) if len(d) else 0,
                "coins": int(ss["sym"].nunique()),
                "mse": {k: float(ss[k].mean()) if len(ss) else None for k in ("se_age", "se_shr", "se_roll")},
                "info_vs_roll_dm": C.dm(dr.to_numpy(), 5),
                "mean_c_lnage": float(ss["c_lnage"].mean()) if len(ss) else None, "mean_slope_shr": float(ss["slope_shr"].mean()) if len(ss) else None}

    for seg in ("llm_in_sample", "clean_holdout"):
        ss = Q[Q["seg"] == seg]
        out[seg] = block(ss)
        if seg == "llm_in_sample":
            out[seg]["cohort_A"] = block(ss[ss["L"] < C.ms(2024, 1, 1)])
            out[seg]["cohort_B"] = block(ss[ss["L"] >= C.ms(2024, 1, 1)])
            out[seg]["S1_targets_before_2024-12-08"] = block(ss[ss["t"] + 30 * DAY <= S1_END])
            out[seg]["S2_min3_coins"] = block(ss, 3)
    return out


# ------------------------------------------------------------------------------------------------------------ PIT check
def truncation_check(n: int = 12) -> dict:
    """Features recomputed from bars cut at the origin (ts + 1 h <= t) equal the full-data values (D-LEADS2-0 d)."""
    S = samples()
    first = S["first"]
    rng = np.random.default_rng(C.SEED + 3)
    btc_full = per_symbol(hourly("BTCUSDT"))
    young = S["is"] + S["ho"]
    rows = []
    for _ in range(n):
        s = young[int(rng.integers(0, len(young)))]
        L = first[s]
        t = int(mondays(L + 10 * DAY, L + 80 * DAY)[int(rng.integers(0, 9))])
        full = per_symbol(hourly(s))
        cut = per_symbol(hourly(s, cut=t))
        bcut = per_symbol(hourly("BTCUSDT", cut=t))
        f1, f2 = rv_features(full, L, t), rv_features(cut, L, t)
        g1 = beta_features(full, L, t, dict(zip(btc_full["b4"].tolist(), btc_full["r4"].tolist())))
        g2 = beta_features(cut, L, t, dict(zip(bcut["b4"].tolist(), bcut["r4"].tolist())))
        same = lambda x, y: (x is None and y is None) or (x is not None and y is not None and np.allclose(  # noqa: E731
            np.array(x, float), np.array(y, float), rtol=1e-12, atol=0, equal_nan=True))
        ok_rv = f1 is not None and f2 is not None and all(same(f1[k], f2[k]) for k in ("a", "fE", "lt", "xh"))
        ok_b = (g1 is None and g2 is None) or (g1 is not None and g2 is not None and all(same(g1[k], g2[k]) for k in g1))
        rows.append({"sym": s, "t": int(t), "age": (t - L) / DAY, "rv_features_equal": bool(ok_rv), "beta_features_equal": bool(ok_b),
                     "fE_full": f1["fE"] if f1 else None, "fE_cut": f2["fE"] if f2 else None,
                     "b_roll_full": g1["b_roll"] if g1 else None, "b_roll_cut": g2["b_roll"] if g2 else None})
    ok = all(r["rv_features_equal"] and r["beta_features_equal"] for r in rows)
    return {"rows": rows, "n": len(rows), "pass": bool(ok and len(rows) >= 10)}


def run() -> dict:
    data, S = load_all()
    res = {"samples": {"is": S["is"], "ho": S["ho"], "excluded_life_base": S["excluded_life_base"], "n_life_bases": S["n_life_bases"],
                       "is_listing_dates": {s: S["first"][s] for s in S["is"]}}}
    R = rv_study(data, S)
    R.to_parquet(C.guard(C.OUT / "age_rv_rows.parquet"), index=False)
    res["rv"] = rv_eval(R)
    Q = beta_study(data, S)
    Q.to_parquet(C.guard(C.OUT / "age_beta_rows.parquet"), index=False)
    res["beta"] = beta_eval(Q)
    C.save("age.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "samples":
        S = samples()
        print(json.dumps({"is": len(S["is"]), "ho": len(S["ho"]), "excluded": S["excluded_life_base"]}, indent=1))
    else:
        r = run()
        for k in ("rv", "beta"):
            for seg in ("llm_in_sample", "clean_holdout"):
                x = r[k][seg]
                print(k, seg, json.dumps(C.jsonable({kk: vv for kk, vv in x.items() if not kk.startswith(("cohort", "S1", "S2"))}), default=str))
