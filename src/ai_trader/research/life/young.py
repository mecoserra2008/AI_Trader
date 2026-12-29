"""H-LIFE-5 (listing-age RV prior), H-LIFE-9 (age-conditioned beta), H-LIFE-10 (new-listing funding vs matched seasoned)
on by1h listings from 2024-12-08 (registered ee63330).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \
        --name life_young -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.life.young
        -> data/research/life/young.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.life import common as C

BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"
ALTF = C.ROOT / "data" / "research" / "altwk" / "raw" / "funding"
H4 = 4 * C.H1
BUCKETS = ((3, 7), (8, 14), (15, 30), (31, 60), (61, 90))
LAM = 0.94


def _hourly(sym: str) -> pl.DataFrame:
    return pl.read_parquet(BY1H / f"{sym}.parquet", columns=["ts", "high", "low", "close", "qv"]).sort("ts")


def per_symbol(sym: str) -> dict:
    """Daily RV (sum of squared consecutive 1h log returns), valid-hour counts, daily qv; 4h boundary log returns."""
    h = _hourly(sym)
    ts = h["ts"].to_numpy()
    c = h["close"].to_numpy().astype(float)
    lc = np.log(np.where(c > 0, c, np.nan))
    r = np.full(len(ts), np.nan)
    if len(ts) > 1:
        ok = np.diff(ts) == C.H1
        r[1:][ok] = np.diff(lc)[ok]
    day = ts // C.DAY
    ud, inv = np.unique(day, return_inverse=True)
    fin = np.isfinite(r)
    rv = np.bincount(inv, weights=np.where(fin, r * r, 0.0), minlength=len(ud))
    nh = np.bincount(inv, weights=fin.astype(float), minlength=len(ud))
    qv = np.bincount(inv, weights=h["qv"].to_numpy().astype(float), minlength=len(ud))
    bnd = ts + C.H1
    k = (bnd % H4) == 0
    bt, bc = bnd[k], lc[k]
    r4 = np.full(len(bt), np.nan)
    if len(bt) > 1:
        ok4 = np.diff(bt) == H4
        r4[1:][ok4] = np.diff(bc)[ok4]
    return {"first_ts": int(ts[0]) if len(ts) else None, "days": ud.astype(np.int64), "rv": rv, "nh": nh, "qv": qv,
            "b4": bt.astype(np.int64), "r4": r4}


def load_all() -> tuple[dict, pd.DataFrame]:
    S = pd.read_parquet(C.out("symbols.parquet"))
    syms = sorted(p.stem for p in BY1H.glob("*.parquet"))
    keep = set(S["sym"]) | {"BTCUSDT"}
    data = {s: per_symbol(s) for s in syms if s in keep}
    return data, S


def _rv_window(d: dict, lo_day: int, hi_day: int) -> tuple[float, float]:
    """Sum of RV and valid hours over days [lo_day, hi_day)."""
    k = (d["days"] >= lo_day) & (d["days"] < hi_day)
    return float(d["rv"][k].sum()), float(d["nh"][k].sum())


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = float(e @ e / max(len(y) - X.shape[1], 1))
    return b, s2


def qlike(rv, f):
    x = np.asarray(rv, float) / np.asarray(f, float)
    return x - np.log(x) - 1.0


# ------------------------------------------------------------------------------------------------------------ LIFE-5
def life5(data: dict, S: pd.DataFrame) -> dict:
    Lmap = dict(zip(S["sym"], S["L"]))
    cens = dict(zip(S["sym"], S["cens"]))
    young = {s: d["first_ts"] for s, d in data.items() if s != "BTCUSDT" and d["first_ts"] is not None and d["first_ts"] >= C.YOUNG_L0}
    btc = data["BTCUSDT"]
    origins = C.mondays(C.ms(2024, 12, 16), C.ms(2026, 12, 7))
    # seasoned HAR rows (age lower bound > 180 d at origin)
    har = []
    for s, d in data.items():
        if s == "BTCUSDT":
            continue
        L = Lmap.get(s, d["first_ts"])
        days, rv, nh = d["days"], d["rv"], d["nh"]
        valid = nh >= 20
        for t in origins:
            if (t - L) / C.DAY <= 180:
                continue
            td = t // C.DAY
            x = _har_x(days, rv, valid, td)
            if x is None:
                continue
            tgt, n = _rv_window(d, td, td + 7)
            if n < 150:
                continue
            har.append((int(t), *x, np.log(tgt * 168 / n / 7)))
    har = np.array(har) if har else np.zeros((0, 5))
    # young coin-weeks, sequential walk-forward
    rows = []
    past = []          # (origin, age, lF_P, lF_B, lRV, X_P...) realised young rows
    for t in origins:
        td = t // C.DAY
        bt, bn = _rv_window(btc, td - 7, td)
        lbtc = np.log(max(bt * 168 / max(bn, 1) / 7, 1e-12)) if bn >= 100 else np.nan
        cand = []
        for s, L in young.items():
            a = (t - L) / C.DAY
            if a < 3 or a > 90:
                continue
            d = data[s]
            days, rv, nh = d["days"], d["rv"], d["nh"]
            valid = (nh >= 20) & (days < td) & (days > L // C.DAY)
            if valid.sum() < 1:
                continue
            ew = None
            for v in rv[valid]:
                ew = v if ew is None else LAM * ew + (1 - LAM) * v
            fb_ewma = 7 * ew
            kq = (days < td) & (days >= max(td - 7, L // C.DAY))
            mt = float(np.median(d["qv"][kq])) if kq.any() else np.nan
            tgt, n = _rv_window(d, td, td + 7)
            rv7 = tgt * 168 / n if n >= 150 else np.nan
            xh = _har_x(days, rv, (nh >= 20), td) if a >= 30 else None
            cand.append((s, a, fb_ewma, xh, np.log(max(mt, 1.0)) if np.isfinite(mt) else np.nan, rv7))
        # fits on rows with targets realised (origin <= t - 7 d)
        hr = har[har[:, 0] <= t - 7 * C.DAY] if len(har) else har
        hb = _ols(np.c_[np.ones(len(hr)), hr[:, 1:4]], hr[:, 4]) if len(hr) >= 50 else None
        pr = [p for p in past if p["t"] <= t - 7 * C.DAY]
        if len(pr) >= 100 and np.isfinite(lbtc):
            Xp = np.array([[1.0, np.log(p["a"]), p["lt"], p["lbtc"]] for p in pr])
            yp = np.array([p["lrv"] - np.log(7) for p in pr])
            okp = np.all(np.isfinite(Xp), axis=1) & np.isfinite(yp)
            pb = _ols(Xp[okp], yp[okp]) if okp.sum() >= 50 else None
        else:
            pb = None
        wb = {}
        for bk in range(len(BUCKETS)):
            pe = [p for p in pr if _bucket(p["a"]) == bk and np.isfinite(p.get("fP", np.nan)) and np.isfinite(p["rv7"])]
            if len(pe) >= 30:
                vb = np.var([np.log(p["rv7"] / p["fB"]) for p in pe], ddof=1)
                vp = np.var([np.log(p["rv7"] / p["fP"]) for p in pe], ddof=1)
                wb[bk] = vb / (vb + vp)
        for s, a, fbe, xh, lt, rv7 in cand:
            if a >= 30 and xh is not None and hb is not None:
                fB = 7 * np.exp(np.array([1.0, *xh]) @ hb[0] + hb[1] / 2)
                kind = "har"
            else:
                fB = fbe
                kind = "ewma"
            fP = np.nan
            if pb is not None and np.isfinite(lt):
                fP = 7 * np.exp(np.array([1.0, np.log(a), lt, lbtc]) @ pb[0] + pb[1] / 2)
            rec = {"t": int(t), "sym": s, "a": a, "fB": fB, "fE": fbe, "fP": fP, "kind": kind, "rv7": rv7, "lt": lt, "lbtc": lbtc}
            if np.isfinite(fP) and fB > 0:
                w = wb.get(_bucket(a), 0.5)
                rec["w"] = w
                rec["fBL"] = float(np.exp(w * np.log(fP) + (1 - w) * np.log(fB)))
            rows.append(rec)
            if np.isfinite(rv7) and rv7 > 0:
                past.append({**rec, "lrv": np.log(rv7)})
    R = pd.DataFrame(rows)
    R.to_parquet(C.out("life5_rows.parquet"), index=False)
    sc = R[np.isfinite(R["rv7"]) & (R["rv7"] > 0) & R["fBL"].notna()] if "fBL" in R else R.iloc[0:0]
    sc = sc.assign(qB=qlike(sc["rv7"], sc["fB"]), qBL=qlike(sc["rv7"], sc["fBL"]), qE=qlike(sc["rv7"], sc["fE"]), qP=qlike(sc["rv7"], sc["fP"]))
    g = sc.groupby("t").filter(lambda x: len(x) >= 3).groupby("t")
    d = (g["qB"].mean() - g["qBL"].mean())
    out = {"young_listings": len(young), "young_rows": int(len(R)), "scored_rows": int(len(sc))}
    for seg, lo, hi in (("llm_in_sample", 0, C.ms(2026, 6, 22)), ("clean_holdout", C.HO0, C.ms(2026, 12, 7))):
        dd = d[(d.index >= lo) & (d.index <= hi)]
        ss = sc[(sc["t"] >= lo) & (sc["t"] <= hi) & sc["t"].isin(dd.index)]
        out[seg] = {"dm": C.dm(dd.to_numpy(), 2), "weeks": int(len(dd)), "coin_weeks": int(len(ss)),
                    "coins": int(ss["sym"].nunique()),
                    "mean_qlike": {"own_B": float(ss["qB"].mean()) if len(ss) else None, "blend": float(ss["qBL"].mean()) if len(ss) else None,
                                   "ewma_only": float(ss["qE"].mean()) if len(ss) else None, "prior_only": float(ss["qP"].mean()) if len(ss) else None},
                    "share_har": float((ss["kind"] == "har").mean()) if len(ss) else None, "mean_w": float(ss["w"].mean()) if len(ss) else None}
    return out


def _bucket(a: float) -> int:
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= a <= hi + 0.999:
            return i
    return -1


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


# ------------------------------------------------------------------------------------------------------------ LIFE-9
def life9(data: dict, S: pd.DataFrame) -> dict:
    Lmap = dict(zip(S["sym"], S["L"]))
    btc = data["BTCUSDT"]
    bmap = dict(zip(btc["b4"].tolist(), btc["r4"].tolist()))
    young = {s: d["first_ts"] for s, d in data.items() if s != "BTCUSDT" and d["first_ts"] is not None and d["first_ts"] >= C.YOUNG_L0}
    origins = C.mondays(C.ms(2024, 12, 16), C.ms(2026, 11, 16))
    # alt index (descriptive): mean 4h return of perps with lower-bound age >= 180 d
    alt: dict[int, list] = {}
    for s, d in data.items():
        if s == "BTCUSDT":
            continue
        L = Lmap.get(s, d["first_ts"])
        ok = (d["b4"] - L >= 180 * C.DAY) & np.isfinite(d["r4"])
        for b, r in zip(d["b4"][ok].tolist(), d["r4"][ok].tolist()):
            alt.setdefault(b, []).append(r)
    amap = {b: float(np.mean(v)) for b, v in alt.items() if len(v) >= 20}
    del alt

    def beta(bs, rs, ref):
        x = np.array([ref.get(b, np.nan) for b in bs])
        ok = np.isfinite(x) & np.isfinite(rs)
        if ok.sum() < 2:
            return np.nan, 0, np.nan
        xx, yy = x[ok], rs[ok]
        v = np.var(xx)
        if v <= 0:
            return np.nan, int(ok.sum()), np.nan
        cv = np.mean((xx - xx.mean()) * (yy - yy.mean()))
        cr = cv / np.sqrt(v * np.var(yy)) if np.var(yy) > 0 else np.nan
        return cv / v, int(ok.sum()), cr

    rows = []
    for t in origins:
        for s, L in young.items():
            a = (t - L) / C.DAY
            if a < 7 or a > 180:
                continue
            d = data[s]
            kp = (d["b4"] > max(t - 30 * C.DAY, L)) & (d["b4"] <= t)
            bp, npp, _ = beta(d["b4"][kp], d["r4"][kp], bmap)
            _, _, ca = beta(d["b4"][kp], d["r4"][kp], amap)
            kf = (d["b4"] > t) & (d["b4"] <= t + 30 * C.DAY)
            bf, nf, _ = beta(d["b4"][kf], d["r4"][kf], bmap)
            kq = (d["days"] < t // C.DAY) & (d["days"] >= t // C.DAY - 30)
            mt = float(np.median(d["qv"][kq])) if kq.any() else np.nan
            if npp < 42 or not np.isfinite(bp):
                continue
            rows.append({"t": int(t), "sym": s, "a": a, "b_roll": bp, "b_next": bf if nf >= 150 else np.nan, "lt": np.log(max(mt, 1.0)),
                         "corr_alt": ca})
    R = pd.DataFrame(rows)
    R["la"] = np.log(R["a"])
    preds = []
    for t in np.sort(R["t"].unique()):
        tr = R[(R["t"] + 30 * C.DAY <= t) & R["b_next"].notna()]
        te = R[R["t"] == t]
        if len(tr) < 200:
            continue
        X = np.c_[np.ones(len(tr)), tr["b_roll"], tr["la"], tr["lt"], tr["la"] * tr["b_roll"]]
        b, _ = _ols(X, tr["b_next"].to_numpy())
        Xt = np.c_[np.ones(len(te)), te["b_roll"], te["la"], te["lt"], te["la"] * te["b_roll"]]
        preds.append(te.assign(b_age=Xt @ b, c_lnage=b[2]))
    Q = pd.concat(preds, ignore_index=True) if preds else R.iloc[0:0]
    Q = Q[Q["b_next"].notna()].copy()
    Q["se_roll"] = (Q["b_next"] - Q["b_roll"]) ** 2
    Q["se_age"] = (Q["b_next"] - Q["b_age"]) ** 2
    Q.to_parquet(C.out("life9_rows.parquet"), index=False)
    g = Q.groupby("t")
    d = g["se_roll"].mean() - g["se_age"].mean()
    out = {"young_listings": len(young), "rows": int(len(R)), "scored_rows": int(len(Q))}
    for seg, lo, hi in (("llm_in_sample", 0, C.ms(2026, 5, 25)), ("clean_holdout", C.HO0, C.ms(2026, 11, 16))):
        dd = d[(d.index >= lo) & (d.index <= hi)]
        ss = Q[(Q["t"] >= lo) & (Q["t"] <= hi)]
        out[seg] = {"dm": C.dm(dd.to_numpy(), 4), "weeks": int(len(dd)), "coin_weeks": int(len(ss)), "coins": int(ss["sym"].nunique()),
                    "mse_roll": float(ss["se_roll"].mean()) if len(ss) else None, "mse_age": float(ss["se_age"].mean()) if len(ss) else None}
    isr = R[R["t"] <= C.ms(2026, 5, 25)].dropna(subset=["b_next"])
    if len(isr) > 50:
        b, _ = _ols(np.c_[np.ones(len(isr)), isr["b_roll"], isr["la"], isr["lt"], isr["la"] * isr["b_roll"]], isr["b_next"].to_numpy())
        out["descriptive_IS_fit"] = {"a": b[0], "b_roll": b[1], "c_lnage": b[2], "d_lnturn": b[3], "e_inter": b[4]}
        ca = isr.dropna(subset=["corr_alt"])
        bb, _ = _ols(np.c_[np.ones(len(ca)), ca["la"]], ca["corr_alt"].to_numpy())
        out["descriptive_corr_alt_on_lnage"] = {"slope": bb[1], "n": len(ca)}
        bb2, _ = _ols(np.c_[np.ones(len(isr)), isr["la"]], isr["b_roll"].to_numpy())
        out["descriptive_beta_roll_on_lnage"] = {"slope": bb2[1]}
    return out


# ------------------------------------------------------------------------------------------------------------ LIFE-10
def life10(data: dict, S: pd.DataFrame) -> dict:
    from ai_trader.research.life import data as LD

    Lmap = dict(zip(S["sym"], S["L"]))
    bars, _ = LD.load_bars()
    syms = sorted(bars)
    # daily funding sums (altwk only)
    fund = {}
    for s in syms:
        p = ALTF / f"{s}.parquet"
        if p.exists():
            a = pl.read_parquet(p).filter(pl.col("ts") >= C.BY1H_START).sort("ts")
            u, v = LD.funding_days(a["ts"].to_numpy().astype(np.int64), a["rate"].to_numpy().astype(float))
            fund[s] = dict(zip(u.tolist(), v.tolist()))
    d0 = C.BY1H_START // C.DAY + 7
    d1 = max(int(b["bday"][-1]) for b in bars.values())
    ndays = d1 - d0 + 1
    t7 = np.full((ndays, len(syms)), np.nan)
    for j, s in enumerate(syms):
        b = bars[s]
        bd, tu = b["bday"], b["turnover"].astype(float)
        ser = pd.Series(tu, index=bd)
        full = ser.reindex(np.arange(bd[0], bd[-1] + 1))
        med = full.rolling(7, min_periods=3).median().shift(1)        # days d-7 .. d-1
        idx = med.index.to_numpy()
        k = (idx >= d0) & (idx <= d1)
        t7[idx[k] - d0, j] = med.to_numpy()[k]
    young = {s: d["first_ts"] for s, d in data.items() if s != "BTCUSDT" and d["first_ts"] is not None and d["first_ts"] >= C.YOUNG_L0 and s in set(syms)}
    jix = {s: j for j, s in enumerate(syms)}
    ages_L = np.array([Lmap.get(s, bars[s]["bday"][0] * C.DAY) for s in syms])
    rows = []
    for s, L in young.items():
        ld = L // C.DAY
        diffs = []
        for age in range(1, 31):
            dd = ld + age
            if dd < d0 or dd > d1 or s not in fund or dd not in fund[s]:
                continue
            row = t7[dd - d0]
            ok = np.isfinite(row)
            if ok.sum() < 30 or not np.isfinite(row[jix[s]]):
                continue
            qs = np.quantile(row[ok], np.linspace(0, 1, 11))
            dec = lambda v: int(np.clip(np.searchsorted(qs[1:-1], v, side="right"), 0, 9))  # noqa: E731
            mydec = dec(row[jix[s]])
            seasoned = ok & ((dd * C.DAY - ages_L) >= 180 * C.DAY)
            ctrl = [fund[syms[j]][dd] for j in np.where(seasoned)[0] if dec(row[j]) == mydec and syms[j] in fund and dd in fund[syms[j]]]
            if len(ctrl) < 3:
                continue
            diffs.append(fund[s][dd] - float(np.mean(ctrl)))
        if len(diffs) >= 10:
            rows.append({"sym": s, "L": int(L), "n_days": len(diffs), "mean_diff": float(np.mean(diffs)),
                         "week": int((ld + 3) // 7)})
    R = pd.DataFrame(rows)
    R.to_parquet(C.out("life10_rows.parquet"), index=False)
    out = {"listings": int(len(R))}
    for seg, k in (("llm_in_sample", R["L"] <= C.ms(2026, 5, 31)), ("clean_holdout", R["L"] >= C.CUT)):
        x = R[k]
        cm = C.cluster_mean((x["mean_diff"] + 0.001).to_numpy(), x["week"].to_numpy()) if len(x) >= 3 else {"n": len(x)}
        out[seg] = {"n_listings": int(len(x)), "mean_diff": float(x["mean_diff"].mean()) if len(x) else None,
                    "median_diff": float(x["mean_diff"].median()) if len(x) else None,
                    "test_vs_minus_0.001": cm,
                    "p_reg": cm.get("p_lt"), "p_opp": cm.get("p_gt"),
                    "by_quarter": x.assign(q=pd.to_datetime(x["L"], unit="ms").dt.to_period("Q").astype(str)).groupby("q")["mean_diff"].agg(["mean", "count"]).to_dict("index") if len(x) else {}}
    return out


def run() -> dict:
    data, S = load_all()
    res = {"life5": life5(data, S), "life9": life9(data, S)}
    res["life10"] = life10(data, S)
    lp = pd.read_parquet(C.out("notices.parquet"))
    lp = lp[lp["kind"] == "lperp"].groupby("sym")["kt"].min()
    yl = {s: d["first_ts"] for s, d in data.items() if s != "BTCUSDT" and d["first_ts"] is not None and d["first_ts"] >= C.YOUNG_L0}
    agree = [abs(yl[s] - lp[s]) <= 2 * C.DAY for s in yl if s in lp.index]
    res["listing_check"] = {"young": len(yl), "with_notice": len(agree), "within_2d": int(np.sum(agree))}
    C.save("young.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({k: {kk: vv for kk, vv in v.items() if kk not in ("by_quarter",)} if isinstance(v, dict) else v
                                 for k, v in r.items()}), indent=1, default=str)[:6000])
