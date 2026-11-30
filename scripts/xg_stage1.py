"""XG stage 1 on the REST history (research/hypotheses_pending/XG.yaml): H-XG-1..11, 17..26 (H-XG-12..16 are tick-level,
stage 2; H-XG-27 needs a liquidation record). Writes data/research/xg/stage1.json; recording is a separate step
(`record_stage1`) run under the results lock. Everything here follows the registration; deviations are labelled."""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_trader.research import xg  # noqa: E402

H = 3_600_000
D = 86_400_000
M = 60_000


def log(msg: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S} {msg}", flush=True)


# --------------------------------------------------------------------------------------------------------- data
def load_master(rest_dir: Path) -> pl.DataFrame:
    """One row per minute (open time, UTC ms). Closes forward-filled; h / l of empty minutes = close; turnover 0.
    Built with numpy scatter (no joins) to keep memory small."""
    spec = [
        ("XAUUSDT_last", "X", ("h", "l", "c", "turnover")), ("XAUUSDT_index", "Xi", ("c",)),
        ("XAUUSDT_mark", "Xm", ("h", "l", "c")), ("XAUUSDT_premium", "Xp", ("c",)),
        ("XAUTUSDT_last", "T", ("h", "l", "c", "turnover")), ("XAUTUSDT_index", "Ti", ("c",)),
        ("XAUTUSDT_mark", "Tm", ("h", "l", "c")), ("XAUTUSDT_premium", "Tp", ("c",)),
        ("PAXGUSDT_last", "P", ("h", "l", "c", "turnover")), ("PAXGUSDT_index", "Pi", ("c",)),
        ("PAXGUSDT_premium", "Pp", ("c",)),
        ("XAUTPERP_last", "TC", ("c", "turnover")), ("PAXGPERP_last", "PC", ("c", "turnover")),
        ("SPOT_XAUTUSDT_last", "S", ("h", "l", "c", "turnover")), ("SPOT_USDCUSDT_last", "U", ("c", "turnover")),
    ]
    spec = [x for x in spec if (rest_dir / f"{x[0]}.parquet").exists()]
    lo, hi = None, None
    for name, _, _ in spec:
        t = pl.read_parquet(rest_dir / f"{name}.parquet", columns=["ts"])["ts"]
        lo = t.min() if lo is None else min(lo, t.min())
        hi = t.max() if hi is None else max(hi, t.max())
    n = (hi - lo) // M + 1
    cols: dict[str, np.ndarray] = {"ts": np.arange(lo, hi + 1, M, dtype=np.int64)}
    for name, pre, want in spec:
        df = pl.read_parquet(rest_dir / f"{name}.parquet", columns=["ts", *want])
        idx = ((df["ts"].to_numpy() - lo) // M).astype(np.int64)
        c = np.full(n, np.nan)
        c[idx] = df["c"].to_numpy()
        have = np.zeros(n, dtype=bool)
        have[idx] = True
        # forward fill the close
        pos = np.where(np.isfinite(c), np.arange(n), -1)
        np.maximum.accumulate(pos, out=pos)
        cf = np.where(pos >= 0, c[np.maximum(pos, 0)], np.nan)
        cols[f"{pre}_c"] = cf
        for w in want:
            if w in ("h", "l"):
                x = np.where(have, 0.0, np.nan)
                x[idx] = df[w].to_numpy()
                cols[f"{pre}_{w}"] = np.where(np.isfinite(x), x, cf)
            elif w == "turnover":
                x = np.zeros(n)
                x[idx] = df[w].to_numpy()
                cols[f"{pre}_turnover"] = x
        del df
    return pl.DataFrame(cols)


def funding_dict(rest_dir: Path, sym: str) -> dict[int, float]:
    p = rest_dir / f"{sym}_funding.parquet"
    if not p.exists():
        return {}
    f = pl.read_parquet(p)
    return dict(zip(f["ts"].to_list(), f["rate"].to_list(), strict=True))


def seg_arr(ts):
    return xg.segment_of(np.asarray(ts))


def leg(g: pl.DataFrame, pre: str, sym: str) -> xg.Leg:
    return xg.Leg(sym, g[f"{pre}_h"].to_numpy(), g[f"{pre}_l"].to_numpy(), g[f"{pre}_c"].to_numpy())


def fresh(g: pl.DataFrame, pre: str) -> np.ndarray:
    return (g[f"{pre}_turnover"].to_numpy() > 0) & np.isfinite(g[f"{pre}_c"].to_numpy())


def summarize_trades(trades: list[xg.Trade], ts: np.ndarray, extra_cols: dict | None = None) -> dict:
    out = {}
    if not trades:
        for s in ("llm_in_sample", "clean_holdout", "forward"):
            out[s] = xg.cluster_boot_mean(np.array([]), np.array([]))
        return out
    net = np.array([t.net for t in trades])
    gross = np.array([t.gross for t in trades])
    fees = np.array([t.fees for t in trades])
    fund = np.array([t.fund for t in trades])
    tsig = np.array([ts[t.t_sig] for t in trades])
    hold_h = np.array([(ts[t.t_out] - ts[t.t_in]) / H for t in trades])
    mk = np.array([sum(t.makers_in) + sum(t.makers_out) for t in trades])
    seg = seg_arr(tsig)
    day = xg.day_of(tsig)
    for s in ("llm_in_sample", "clean_holdout", "forward"):
        k = seg == s
        r = xg.cluster_boot_mean(net[k], day[k])
        if k.any():
            r.update({"gross_mean": float(gross[k].mean()), "fees_mean": float(fees[k].mean()),
                      "funding_mean": float(fund[k].mean()), "hold_h_median": float(np.median(hold_h[k])),
                      "maker_fill_share": float(mk[k].mean() / 4), "win_rate": float((net[k] > 0).mean()),
                      "sum_net_bp": float(net[k].sum()),
                      "first": xg.utc(int(tsig[k].min())), "last": xg.utc(int(tsig[k].max())),
                      "reasons": {r_: int(sum(1 for t, kk in zip(trades, k, strict=True) if kk and t.reason == r_))
                                  for r_ in ("revert", "time", "stop", "end")}})
            span_y = (ts[-1] - max(ts[0], tsig[k].min())) / (365.25 * D) if s != "llm_in_sample" else (
                min(xg.CUTOFF_MS, ts[-1]) - ts[0]) / (365.25 * D)
            r["net_bp_per_year"] = float(net[k].sum() / span_y) if span_y > 0 else None
        out[s] = r
    return out


# ------------------------------------------------------------------------------------------------- helpers: sessions
def session_mask(g: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ts = g["ts"].to_numpy()
    cal = xg.gold_open(ts)
    xi = g["Xi_c"].to_numpy() if "Xi_c" in g.columns else None
    stale = np.zeros(len(ts), dtype=bool)
    if xi is not None:
        ok = np.isfinite(xi)
        st = np.zeros(len(ts), dtype=bool)
        idx = np.flatnonzero(ok)
        st[idx] = xg.stale_runs(xi[idx], 30)
        stale = st | ~ok
    return cal & ~stale, cal


def reopen_events(ts: np.ndarray, sess: np.ndarray, kind: str = "weekend") -> list[dict]:
    """Closures from the calendar: weekend (Fri 17:00 ET .. Sun 18:00 ET) or daily break (Mon-Thu 17:00 .. 18:00 ET).
    Returns for each: i_last (last session minute before the closure), i_open (the reopen minute = 18:00 ET minute)."""
    wd, hm, _ = xg.ny_parts(ts)
    out = []
    opens = np.flatnonzero((hm == 18 * 60) & ((wd == 7) if kind == "weekend" else np.isin(wd, (1, 2, 3, 4))))
    for i in opens:
        # last session minute before the closure (holidays push it earlier via the stale-index flag)
        lo = i - (60 * 60 if kind == "weekend" else 3 * 60)
        lo = max(0, lo)
        if kind == "weekend":
            lo = max(0, i - 4 * 24 * 60)
        prev = np.flatnonzero(sess[lo:i - 1])
        if len(prev) == 0:
            continue
        i_last = lo + prev[-1]
        if kind == "weekend" and (ts[i] - ts[i_last]) < 40 * H:
            continue
        if kind == "daily" and not (55 * M <= ts[i] - ts[i_last] <= 3 * H):
            continue
        out.append({"i_last": int(i_last), "i_open": int(i), "ts_open": int(ts[i]), "ts_last": int(ts[i_last])})
    return out


def ols_slope(y: np.ndarray, x: np.ndarray, null: float = 0.5) -> dict:
    import statsmodels.api as sm
    from scipy import stats
    k = np.isfinite(y) & np.isfinite(x)
    y, x = y[k], x[k]
    n = len(y)
    if n < 4:
        return {"n": n}
    res = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC3")
    b, se = float(res.params[1]), float(res.bse[1])
    t = (b - null) / se if se > 0 else float("nan")
    dfree = n - 2
    return {"n": n, "a": float(res.params[0]), "b": b, "se": se, "r2": float(res.rsquared),
            "p_gt": float(stats.t.sf(t, dfree)), "p_lt": float(stats.t.cdf(t, dfree)),
            "b_hi95": float(b + stats.t.ppf(0.95, dfree) * se), "b_lo95": float(b - stats.t.ppf(0.95, dfree) * se),
            "corr": float(np.corrcoef(x, y)[0, 1]) if n > 2 else None}


# ------------------------------------------------------------------------------------------------- H-XG-1 / 21
def stationarity(g: pl.DataFrame, s: np.ndarray, valid: np.ndarray, use_session_days: bool) -> dict:
    ts = g["ts"].to_numpy()
    b5 = ts // (5 * M)
    df = pl.DataFrame({"ts": ts, "b5": b5, "s": s, "v": valid}).filter(pl.col("v") & pl.col("s").is_finite())
    df = df.group_by("b5").agg(pl.col("ts").last(), pl.col("s").last()).sort("ts")
    t5, s5 = df["ts"].to_numpy(), df["s"].to_numpy()
    if use_session_days:
        _, _, sday = xg.ny_parts(t5)
    else:
        sday = xg.day_of(t5)
    wk = pl.Series(t5).cast(pl.Datetime("ms", "UTC"))
    iso = (wk.dt.iso_year() * 100 + wk.dt.week()).to_numpy()
    seg = seg_arr(t5)
    out = {}
    for sname in ("llm_in_sample", "clean_holdout"):
        k = seg == sname
        weeks = []
        for w in np.unique(iso[k]):
            kk = k & (iso == w)
            if len(np.unique(sday[kk])) < 2:
                continue
            r = xg.adf_kpss(s5[kk])
            rt = xg.adf_kpss(s5[kk], trend=True)
            if r.get("ok"):
                weeks.append({"week": int(w), "n": r["n"], "adf_p": r["adf_p"], "kpss_p": r["kpss_p"], "pass": r["pass"],
                              "trend_pass": rt.get("pass"), "median": float(np.median(s5[kk])),
                              "iqr": [float(np.quantile(s5[kk], 0.25)), float(np.quantile(s5[kk], 0.75))]})
        npass = sum(w["pass"] for w in weeks)
        nw = len(weeks)
        hl = xg.ar1_halflife_boot(s5[k], sday[k], 5.0) if k.sum() > 100 else {}
        meds = [w["median"] for w in weeks]
        out[sname] = {"weeks": nw, "pass": npass, "share": npass / nw if nw else None,
                      "p_gt": xg.binom_p_gt(npass, nw), "p_lt": xg.binom_p_lt(npass, nw),
                      "trend_share": (sum(bool(w["trend_pass"]) for w in weeks) / nw) if nw else None,
                      "half_life": hl, "weekly_median_range": [min(meds), max(meds)] if meds else None,
                      "weekly_drift_sd": float(np.std(np.diff(meds))) if len(meds) > 2 else None,
                      "level_median": float(np.median(s5[k])) if k.any() else None,
                      "level_p5_p95": [float(np.quantile(s5[k], 0.05)), float(np.quantile(s5[k], 0.95))] if k.any() else None,
                      "week_rows": weeks}
    return out


def verdict_level(r: dict, holm_reject: bool) -> tuple[str, str]:
    c, i = r["clean_holdout"], r["llm_in_sample"]
    if c["weeks"] < 8 or i["weeks"] < 8:
        return "inconclusive", f"weeks clean {c['weeks']} / in-sample {i['weeks']} (< 8 needed)"
    hl_c, hl_i = c["half_life"], i["half_life"]
    if (c["p_lt"] < 0.05) or (hl_c.get("hl_lo95", 0) > 1440):
        return "contradicts", "share of stationary weeks < 0.5 (mirror test) or half-life lower bound > 1 day"
    cond = (hl_c.get("hl_hi95", np.inf) < 240 and (i["share"] or 0) > 0.5 and hl_i.get("half_life_min", np.inf) < 240)
    if holm_reject and cond:
        return "supports", "share > 0.5 (Holm), half-life upper bound < 240 min, in-sample consistent"
    return "inconclusive", "registered conditions not all met"


# ------------------------------------------------------------------------------------------------- H-XG-3
def decomposition(g: pl.DataFrame, sess: np.ndarray) -> dict:
    ts = g["ts"].to_numpy()
    T, X, Ti, Xi, U = (g[c].to_numpy() for c in ("T_c", "X_c", "Ti_c", "Xi_c", "U_c"))
    ok = sess & np.isfinite(T) & np.isfinite(X) & np.isfinite(Ti) & np.isfinite(Xi) & (g["T_turnover"].to_numpy() > 0) & (
        g["X_turnover"].to_numpy() > 0)
    s1 = 1e4 * np.log(T / X)
    I = 1e4 * np.log(Ti / Xi)
    pT = 1e4 * np.log(T / Ti)
    pX = 1e4 * np.log(X / Xi)
    ub = 1e4 * np.log(U)
    _, _, sday = xg.ny_parts(ts)
    df = pl.DataFrame({"ts": ts, "d": sday, "s1": s1, "I": I, "pT": pT, "pX": pX, "ub": ub, "ok": ok}).filter("ok")
    dd = df.group_by("d").agg(pl.col("ts").min(), pl.len().alias("n"), *[pl.col(c).mean() for c in ("s1", "I", "pT", "pX", "ub")])
    dd = dd.filter(pl.col("n") >= 120).sort("d")
    out = {"levels": {}}
    arr = {c: dd[c].to_numpy() for c in ("s1", "I", "pT", "pX", "ub")}
    tsd = dd["ts"].to_numpy()
    seg = seg_arr(tsd)
    for sname in ("llm_in_sample", "clean_holdout"):
        k = seg == sname
        if k.sum() < 3:
            out[sname] = {"days": int(k.sum())}
            continue
        ch = {c: np.diff(arr[c][k]) for c in arr}
        v = np.var(ch["s1"])
        shares = {c: float(np.cov(ch[c], ch["s1"])[0, 1] / v) for c in ("I", "pT", "pX")}
        shares["pX"] = -shares["pX"]  # s1 = I + pT - pX
        tok = ch["I"] - ch["ub"]
        shares_I_split = {"token_discount_usd": float(np.cov(tok, ch["s1"])[0, 1] / v),
                          "usdt_basis": float(np.cov(ch["ub"], ch["s1"])[0, 1] / v)}
        # moving-block bootstrap (block 5 days) of the I share
        rng = np.random.default_rng(xg.SEED)
        n = len(ch["s1"])
        bl = 5
        nb = int(math.ceil(n / bl))
        bs = []
        for _ in range(4000):
            st = rng.integers(0, max(1, n - bl + 1), size=nb)
            ii = (st[:, None] + np.arange(bl)[None, :]).ravel()[:n]
            a, b = ch["I"][ii], ch["s1"][ii]
            vb = np.var(b)
            bs.append(np.cov(a, b)[0, 1] / vb if vb > 0 else np.nan)
        bs = np.array(bs)
        bs = bs[np.isfinite(bs)]
        out[sname] = {"days": int(k.sum()), "shares": shares, "I_split": shares_I_split,
                      "I_share_lo95": float(np.quantile(bs, 0.05)), "I_share_hi95": float(np.quantile(bs, 0.95)),
                      "p_gt": float((1 + (bs <= 0.5).sum()) / (len(bs) + 1)),
                      "sd_daily_change_bp": {c: float(np.std(ch[c])) for c in ch},
                      "level_mean_bp": {c: float(np.mean(arr[c][k])) for c in arr},
                      "token_discount_usd_mean_bp": float(np.mean(arr["I"][k] - arr["ub"][k]))}
    # weekly level means (descriptive)
    wk = pl.Series(tsd).cast(pl.Datetime("ms", "UTC")).dt.truncate("1mo").cast(pl.Date).cast(pl.Utf8).to_numpy()
    mon = pl.DataFrame({"m": wk, **{c: arr[c] for c in arr}}).group_by("m").agg(*[pl.col(c).mean().round(1) for c in arr]).sort("m")
    out["monthly_levels_bp"] = mon.to_dicts()
    return out


# ------------------------------------------------------------------------------------------------- H-XG-4
def hour_profile_wf(g: pl.DataFrame, A: xg.Leg, B: xg.Leg, valid: np.ndarray, fA: dict, fB: dict, hurdle: float) -> dict:
    ts = g["ts"].to_numpy()
    s = 1e4 * np.log(A.c / B.c)
    wd, hm, sday = xg.ny_parts(ts)
    shour = ((hm - 18 * 60) % 1440) // 60  # 0 = 18:00-19:00 ET ... 22 = 16:00-17:00 ET
    months = pl.Series(ts).cast(pl.Datetime("ms", "UTC")).dt.strftime("%Y-%m").to_numpy()
    trades, folds = [], []
    for mo in sorted(set(months[valid])):
        if mo < "2026-05":
            continue
        k_test = (months == mo)
        t_first = ts[k_test][0]
        first_sday = sday[k_test & valid][0] if (k_test & valid).any() else None
        if first_sday is None:
            continue
        train = valid & (ts < t_first) & (sday < first_sday - 1)  # purge the last session day before the month
        if train.sum() < 5000:
            continue
        df = pl.DataFrame({"d": sday[train], "h": shour[train], "s": s[train]})
        df = df.with_columns((pl.col("s") - pl.col("s").mean().over("d")).alias("dev"))
        prof = df.group_by("h").agg(pl.col("dev").mean()).sort("h")
        pv = dict(zip(prof["h"].to_list(), prof["dev"].to_list(), strict=True))
        best = (0.0, None, None)
        for ha in range(23):
            for hb in range(ha + 1, 23):
                if ha in pv and hb in pv and abs(pv[hb] - pv[ha]) > abs(best[0]):
                    best = (pv[hb] - pv[ha], ha, hb)
        diff, ha, hb = best
        fold = {"month": mo, "h_a": ha, "h_b": hb, "train_diff_bp": diff, "traded": bool(ha is not None and abs(diff) >= hurdle)}
        folds.append(fold)
        if not fold["traded"]:
            continue
        side = 1 if diff > 0 else -1
        for d_ in np.unique(sday[k_test & valid]):
            kd = k_test & valid & (sday == d_)
            ia = np.flatnonzero(kd & (shour == ha))
            ib = np.flatnonzero(kd & (shour == hb))
            if len(ia) == 0 or len(ib) == 0:
                continue
            f = xg.two_leg_fill(A, B, int(ia[0]), side)
            if f is None:
                continue
            t_in, px_in, mk_in = f
            if t_in >= ib[0]:
                continue
            t_out, px_out, mk_out = xg.two_leg_exit(A, B, int(ib[0]), side)
            tr = xg.Trade(side, int(ia[0]), t_in, t_out, px_in, px_out, mk_in, mk_out, reason="hour")
            trades.append(xg.trade_pnl(tr, A, B, ts, fA, fB))
    return {"folds": folds, "trades": summarize_trades(trades, ts)}


# ------------------------------------------------------------------------------------------------- H-XG-5 / 23 / 6
def funding_frame(fa: dict, fb: dict) -> pl.DataFrame:
    a = pl.DataFrame({"ts": list(fa), "fa": [v * 1e4 for v in fa.values()]})
    b = pl.DataFrame({"ts": list(fb), "fb": [v * 1e4 for v in fb.values()]})
    return a.join(b, on="ts", how="inner").sort("ts")


def carry_sign(fa: dict, fb: dict) -> dict:
    """df = fb - fa ... registered as df = f(denominator leg) - f(numerator leg) for s1 (fX - fT): d=+1 = long the spread."""
    f = funding_frame(fa, fb)
    df_ = (f["fb"] - f["fa"]).to_numpy()
    tsp = f["ts"].to_numpy()
    tm = pl.Series(df_).rolling_mean(42).shift(1).to_numpy()
    d = np.sign(tm)
    c = d * df_
    seg = seg_arr(tsp)
    out = {}
    for s in ("llm_in_sample", "clean_holdout", "forward"):
        k = (seg == s) & np.isfinite(c)
        r = xg.nw_mean_test(c[k], 42)
        kk = seg == s
        if kk.sum() > 1:
            x = df_[kk]
            r.update({"mean_df_bp": float(x.mean()), "mean_df_bp_per_year": float(x.mean() * 6 * 365),
                      "mean_carry_bp_per_year": float(np.nanmean(c[k]) * 6 * 365) if k.any() else None,
                      "p_same_sign": float((np.sign(x[1:]) == np.sign(x[:-1])).mean()),
                      "ar1": float(np.corrcoef(x[1:], x[:-1])[0, 1]) if x.std() > 0 else None,
                      "share_d_pos": float((d[k] > 0).mean()) if k.any() else None,
                      "mean_fa_bp": float(f["fa"].to_numpy()[kk].mean()), "mean_fb_bp": float(f["fb"].to_numpy()[kk].mean()),
                      "prints": int(kk.sum())})
        out[s] = r
    return out


def carry_trade(g: pl.DataFrame, A: xg.Leg, B: xg.Leg, fa: dict, fb: dict, start_ms: int) -> dict:
    ts = g["ts"].to_numpy()
    f = funding_frame(fa, fb)
    df_ = (f["fb"] - f["fa"]).to_numpy()
    tsp = f["ts"].to_numpy()
    wd, _, _ = xg.ny_parts(ts)
    dt = pl.Series(ts).cast(pl.Datetime("ms", "UTC"))
    utc_wd = dt.dt.weekday().cast(pl.Int32).to_numpy()
    utc_hm = (dt.dt.hour().cast(pl.Int32) * 60 + dt.dt.minute().cast(pl.Int32)).to_numpy()
    mondays = np.flatnonzero((utc_wd == 1) & (utc_hm == 0) & (ts >= start_ms))
    pos = np.zeros(len(ts))
    cost = np.zeros(len(ts))
    cur = 0
    changes = []
    for i in mondays:
        prev = df_[tsp < ts[i]]
        if len(prev) < 42:
            continue
        dnew = int(np.sign(prev[-42:].mean()))
        if dnew == cur:
            pos[i:] = cur
            continue
        # trade: exit cur (if any) and enter dnew, maker-first per leg
        c_bp = 0.0
        for side_chg in ([(-cur)] if cur else []) + ([dnew] if dnew else []):
            fl = xg.two_leg_fill(A, B, i, side_chg)
            if fl is None:  # neither maker leg filled in 5 min -> registered: re-arm; here take at t+5 as taker
                k5 = min(i + 5, len(ts) - 1)
                fl = (k5, (A.c[k5], B.c[k5]), (False, False))
            _, (pa, pb), (ma, mb) = fl
            c_bp += xg.fee_bp(A.sym, ma) + xg.fee_bp(B.sym, mb)
            # slippage of the fill vs the signal close, signed for the traded direction
            c_bp += side_chg * (1e4 * math.log(pa / A.c[i]) - 1e4 * math.log(pb / B.c[i]))
        cost[i] += c_bp
        changes.append({"ts": xg.utc(int(ts[i])), "from": cur, "to": dnew, "cost_bp": c_bp})
        cur = dnew
        pos[i:] = cur
    # daily P&L at 00:00 UTC marks
    day = xg.day_of(ts)
    lA, lB = np.log(A.c), np.log(B.c)
    r = np.zeros(len(ts))
    r[1:] = 1e4 * ((lA[1:] - lA[:-1]) - (lB[1:] - lB[:-1])) * pos[:-1]
    fund = np.zeros(len(ts))
    idx = np.searchsorted(ts, tsp)  # print time -> minute index of the minute starting at the print
    for j, i in enumerate(idx):
        if 0 < i < len(ts):
            fund[i] += pos[i - 1] * df_[j]  # position held over the print (from the minute before)
    dfp = pl.DataFrame({"day": day, "mtm": r, "fund": fund, "cost": cost, "pos": pos}).group_by("day").agg(
        pl.col("mtm").sum(), pl.col("fund").sum(), pl.col("cost").sum(), pl.col("pos").abs().max()).sort("day")
    dfp = dfp.filter(pl.col("pos") > 0)
    net = (dfp["mtm"] + dfp["fund"] - dfp["cost"]).to_numpy()
    dday = dfp["day"].to_numpy() * D
    seg = seg_arr(dday)
    out = {"changes": changes}
    for s in ("llm_in_sample", "clean_holdout", "forward"):
        k = seg == s
        rr = xg.nw_mean_test(net[k], 5)
        if k.sum() > 2:
            rr.update({"days": int(k.sum()), "carry_bp_day": float(dfp["fund"].to_numpy()[k].mean()),
                       "drift_bp_day": float(dfp["mtm"].to_numpy()[k].mean()),
                       "cost_bp_day": float(dfp["cost"].to_numpy()[k].mean()),
                       "net_bp_per_year": float(net[k].mean() * 365), "sd_bp_day": float(net[k].std()),
                       "sharpe_ann": float(net[k].mean() / net[k].std() * math.sqrt(365)) if net[k].std() > 0 else None})
        out[s] = rr
    out["_daily"] = {"day": dday.tolist(), "net": net.tolist()}
    return out


# ------------------------------------------------------------------------------------------------- H-XG-7
def preprint(g: pl.DataFrame, pre: str, fund: dict) -> dict:
    ts = g["ts"].to_numpy()
    if f"{pre}p_c" not in g.columns:
        return {}
    c, ic, pc = g[f"{pre}_c"].to_numpy(), g[f"{pre}i_c"].to_numpy(), g[f"{pre}p_c"].to_numpy()
    p = 1e4 * np.log(c / ic)
    t0 = ts[0]
    ys, yp, tt = [], [], []
    for tau in sorted(fund):
        i = (tau - t0) // M
        if i - 240 < 0 or i + 31 >= len(ts):
            continue
        prem = pc[i - 240:i - 30]
        if not np.isfinite(prem).any():
            continue
        sg = np.sign(np.nanmean(prem))
        if sg == 0:
            continue
        a, b = p[i - 1], p[i - 31]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        ys.append(sg * (a - b))
        yp.append(sg * (p[i + 30] - p[i]) if np.isfinite(p[i + 30]) and np.isfinite(p[i]) else np.nan)
        tt.append(tau)
    ys, yp, tt = np.array(ys), np.array(yp), np.array(tt)
    seg = seg_arr(tt)
    out = {}
    for s in ("llm_in_sample", "clean_holdout", "forward"):
        k = seg == s
        r = xg.nw_mean_test(ys[k], 6)
        r["post_mean"] = float(np.nanmean(yp[k])) if k.any() else None
        r["mean_abs_bp"] = float(np.mean(np.abs(ys[k]))) if k.any() else None
        out[s] = r
    return out


# ------------------------------------------------------------------------------------------------- H-XG-8..11
def closed_hours(g: pl.DataFrame, sess: np.ndarray, fT: dict, fX: dict) -> dict:
    ts = g["ts"].to_numpy()
    T, X, Xi, Ti = (g[c].to_numpy() for c in ("T_c", "X_c", "Xi_c", "Ti_c"))
    s1 = 1e4 * np.log(T / X)
    pX = 1e4 * np.log(X / Xi)
    A, B = leg(g, "T", "XAUTUSDT"), leg(g, "X", "XAUUSDT")
    out = {}
    for kind in ("weekend", "daily"):
        ev = reopen_events(ts, sess, kind)
        rows = []
        for e in ev:
            il, io = e["i_last"], e["i_open"]
            if io + 61 >= len(ts) or not np.isfinite(Xi[il]):
                continue
            r = {"open": xg.utc(e["ts_open"]), "last": xg.utc(e["ts_last"]), "ts_open": e["ts_open"]}
            r["r_T"] = 1e4 * math.log(T[io - 1] / T[il])
            r["r_Ti"] = 1e4 * math.log(Ti[io - 1] / Ti[il])
            r["r_X"] = 1e4 * math.log(X[io - 1] / X[il])
            r["g"] = 1e4 * math.log(Xi[io + 4] / Xi[il])
            r["r_Xi_closed"] = 1e4 * math.log(Xi[io - 1] / Xi[il])  # the index's own move while gold is shut
            r["jump"] = 1e4 * math.log(Xi[io + 4] / Xi[io - 1])     # unregistered descriptive: the reopen jump itself
            r["index_moved_in_closure"] = bool(np.nanmax(np.abs(np.diff(Xi[il:io]))) > 0) if io - il > 2 else None
            r["index_flat_minutes_after_open"] = int(np.argmax(Xi[io:io + 60] != Xi[io - 1])) if (Xi[io:io + 60] != Xi[io - 1]).any() else 60
            # H-XG-10
            lo = max(0, il - 600)
            sv = np.flatnonzero(sess[lo:il + 1])[-60:] + lo
            pbar = float(np.median(pX[sv])) if len(sv) else np.nan
            t0 = io - 1
            d0 = pX[t0] - pbar
            d30 = pX[t0 + 30] - pbar
            dli = 1e4 * math.log(Xi[t0 + 30] / Xi[t0])
            dlp = 1e4 * math.log(X[t0 + 30] / X[t0])
            r.update({"pbar": pbar, "d0": d0, "d30": d30, "dln_index": dli, "dln_perp": dlp})
            # H-XG-11
            s_ref = float(np.median(s1[sv])) if len(sv) else np.nan
            i_sig = io - 10
            Dv = s1[i_sig] - s_ref
            r.update({"s_ref": s_ref, "D": Dv})
            if np.isfinite(Dv) and abs(Dv) >= xg.HURDLE["s1"]:
                side = -int(np.sign(Dv))
                fl = xg.two_leg_fill(A, B, i_sig, side, window=5)
                if fl is None:
                    k5 = i_sig + 5
                    fl = (k5, (A.c[k5], B.c[k5]), (False, False))
                t_in, px_in, mk_in = fl
                i_exit = io + 60
                t_out, px_out, mk_out = xg.two_leg_exit(A, B, i_exit, side)
                tr = xg.trade_pnl(xg.Trade(side, i_sig, t_in, t_out, px_in, px_out, mk_in, mk_out, reason="reopen"),
                                  A, B, ts, fT, fX)
                r["trade"] = {"side": side, "gross": tr.gross, "fees": tr.fees, "fund": tr.fund, "net": tr.net}
            rows.append(r)
        out[kind] = rows
    res = {}
    for kind, rows in out.items():
        if not rows:
            continue
        df = pl.DataFrame([{k: v for k, v in r.items() if k != "trade"} for r in rows])
        seg = seg_arr(df["ts_open"].to_numpy())
        rk = {}
        for s in ("llm_in_sample", "clean_holdout", "forward"):
            k = seg == s
            if k.sum() == 0:
                continue
            g_, rT, rTi, rX = (df[c].to_numpy()[k] for c in ("g", "r_T", "r_Ti", "r_X"))
            rr = {"n": int(k.sum()), "ols_T": ols_slope(g_, rT), "ols_Tindex": ols_slope(g_, rTi),
                  "ols_Xperp": ols_slope(g_, rX), "mean_abs_g": float(np.mean(np.abs(g_))),
                  "jump_on_T_minus_index": ols_slope(df["jump"].to_numpy()[k], rT - df["r_Xi_closed"].to_numpy()[k], null=0.0),
                  "mean_abs_jump": float(np.mean(np.abs(df["jump"].to_numpy()[k]))),
                  "mean_abs_index_closed_move": float(np.mean(np.abs(df["r_Xi_closed"].to_numpy()[k]))),
                  "share_index_moved_in_closure": float(np.mean([bool(x) for x in df["index_moved_in_closure"].to_numpy()[k]])),
                  "median_index_flat_after_open_min": float(np.median(df["index_flat_minutes_after_open"].to_numpy()[k]))}
            # H-XG-10
            d0 = df["d0"].to_numpy()[k]
            q = np.isfinite(d0) & (np.abs(d0) >= 5)
            sg = np.sign(d0[q])
            num = sg * df["dln_index"].to_numpy()[k][q]
            den = sg * (df["dln_index"].to_numpy()[k][q] - df["dln_perp"].to_numpy()[k][q])
            ratio = xg.cluster_boot_ratio(num, den, np.arange(q.sum()))
            halv = np.abs(df["d30"].to_numpy()[k][q]) <= np.abs(d0[q]) / 2
            rr["h10"] = {"qualifying": int(q.sum()), "ratio": ratio, "halving_share": float(halv.mean()) if q.any() else None,
                         "halving_p_gt": xg.binom_p_gt(int(halv.sum()), int(q.sum())),
                         "median_abs_d0": float(np.median(np.abs(d0))) if len(d0) else None}
            # H-XG-11
            tr = [r_["trade"] for r_, kk in zip(rows, k, strict=True) if kk and "trade" in r_]
            net = np.array([t["net"] for t in tr])
            rr["h11"] = xg.cluster_boot_mean(net, np.arange(len(net)))
            rr["h11"]["median_abs_D"] = float(np.nanmedian(np.abs(df["D"].to_numpy()[k])))
            rr["h11"]["share_absD_ge_hurdle"] = float(np.nanmean(np.abs(df["D"].to_numpy()[k]) >= xg.HURDLE["s1"]))
            rk[s] = rr
        res[kind] = rk
    res["_rows"] = out
    return res


# ------------------------------------------------------------------------------------------------- H-XG-17..19
def dated(g: pl.DataFrame, rest_dir: Path, fT: dict) -> dict:
    meta = json.loads((rest_dir / "dated_meta.json").read_text())
    ts = g["ts"].to_numpy()
    t0 = ts[0]
    T = g["T_c"].to_numpy()
    Tto = g["T_turnover"].to_numpy()
    Sc = g["S_c"].to_numpy() if "S_c" in g.columns else None
    Sto = g["S_turnover"].to_numpy() if "S_turnover" in g.columns else None
    fts = np.array(sorted(fT))
    frate = np.array([fT[k] * 1e4 for k in fts])
    fut = {}
    for m in meta:
        p = rest_dir / "dated" / f"{m['symbol']}.parquet"
        if not p.exists():
            continue
        d = pl.read_parquet(p)
        if d.height == 0:
            continue
        fut[m["symbol"]] = (m, d)

    def at(d: pl.DataFrame, t: int):
        r = d.filter(pl.col("ts") == t)
        return (float(r["c"][0]), float(r["turnover"][0]), float(r["h"][0]), float(r["l"][0])) if r.height else None

    def exp_funding(t: int, t_end: int) -> float:
        prev = frate[fts < t][-42:]
        n_left = int(t_end // (4 * H) - t // (4 * H))  # prints in (t, t_end]
        return float(prev.mean() * n_left) if len(prev) else float("nan")

    def i_of(t):
        return int((t - t0) // M)

    rows17, rows18, rows19, contracts = [], [], [], []
    syms = sorted(fut, key=lambda s: fut[s][0]["delivery"])
    for sym in syms:
        m, d = fut[sym]
        dts, dc, dto = d["ts"].to_numpy(), d["c"].to_numpy(), d["turnover"].to_numpy()
        dh, dl = d["h"].to_numpy(), d["l"].to_numpy()
        deliv, Dp = m["delivery"], m.get("delivery_price")
        fresh_share = float((dto > 0).mean())
        info = {"symbol": sym, "launch": xg.utc(m["launch"]), "delivery": xg.utc(deliv), "delivery_price": Dp,
                "rows": int(d.height), "fresh_minute_share": fresh_share, "turnover_usd": float(dto.sum()),
                "deliveryFeeRate": m.get("deliveryFeeRate")}
        obs_b = []
        day = m["launch"] - m["launch"] % D + 8 * H
        traded17 = traded19 = False
        while day <= deliv - D:
            if day < m["launch"] + D:
                day += D
                continue
            i = i_of(day)
            j = np.searchsorted(dts, day)
            if j >= len(dts) or dts[j] != day or i >= len(ts):
                day += D
                continue
            F, fto = dc[j], dto[j]
            b = 1e4 * math.log(F / T[i])
            E = exp_funding(day, deliv)
            x = b - E
            ann = 365 * D / (deliv - day)
            obs_b.append({"t": xg.utc(day), "b": b, "E": E, "x": x, "b_ann_pct": b * ann / 100, "E_ann_pct": E * ann / 100,
                          "fresh": bool(fto > 0 and Tto[i] > 0)})
            fresh_ok = fto > 0 and Tto[i] > 0
            h17 = 2 * 2.0 + 5.5 + 0.0
            if not traded17 and fresh_ok and abs(x) > h17 and Dp:
                side_f = -1 if x > 0 else 1  # short F when rich
                # maker-first fills: F leg in its own minute data, perp leg on the master frame
                fF = None
                for kk in range(j + 1, min(j + 5, len(dts) - 1) + 1):
                    if (side_f > 0 and dl[kk] < F) or (side_f < 0 and dh[kk] > F):
                        fF = (F, True)
                        break
                if fF is None:
                    k5 = min(j + 5, len(dts) - 1)
                    fF = (dc[k5], False)
                fP = xg.maker_first(g["T_h"].to_numpy(), g["T_l"].to_numpy(), T, i, -side_f)
                pP, mP = (fP.px, True) if fP else (T[min(i + 5, len(T) - 1)], False)
                i_del = i_of(deliv)
                if i_del < len(ts):
                    pf = side_f * 1e4 * math.log(Dp / fF[0])
                    pp = -side_f * 1e4 * math.log(T[i_del] / pP)
                    fund = -side_f * -frate[(fts > day) & (fts <= deliv)].sum()  # perp side = -side_f; long pays
                    fees = xg.fee_bp("XAUTUSDT-F", fF[1]) + xg.fee_bp("XAUTUSDT", mP) + xg.fee_bp("XAUTUSDT", False)
                    net = pf + pp + fund - fees
                    rows17.append({"symbol": sym, "t": day, "side_F": side_f, "x": x, "b": b, "E": E, "conv_F": pf,
                                   "perp": pp, "fund": fund, "fees": fees, "net": net, "deliv": deliv,
                                   "realised_fund_bp": float(frate[(fts > day) & (fts <= deliv)].sum())})
                    traded17 = True
            # H-XG-19 spot vs F
            if Sc is not None and not traded19 and Dp and np.isfinite(Sc[i]):
                bs = 1e4 * math.log(F / Sc[i])
                h19 = 10 + 2.0 + 0.0 + 10
                if fto > 0 and Sto[i] > 0 and abs(bs) > h19:
                    side_f = -1 if bs > 0 else 1
                    i_del = i_of(deliv)
                    if i_del < len(ts):
                        pf = side_f * 1e4 * math.log(Dp / F)
                        ps = -side_f * 1e4 * math.log(Sc[i_del] / Sc[i])
                        fees = 10 + 2.0 + 10
                        rows19.append({"symbol": sym, "t": day, "side_F": side_f, "bs": bs, "net": pf + ps - fees,
                                       "reverse_needs_spot_margin": bool(side_f > 0), "deliv": deliv})
                        traded19 = True
            day += D
        info["basis_obs"] = len(obs_b)
        if obs_b:
            info["b_median_bp"] = float(np.median([o["b"] for o in obs_b]))
            info["x_median_bp"] = float(np.nanmedian([o["x"] for o in obs_b]))
            info["b_ann_pct_median"] = float(np.median([o["b_ann_pct"] for o in obs_b]))
            info["E_ann_pct_median"] = float(np.nanmedian([o["E_ann_pct"] for o in obs_b]))
            info["fresh_obs_share"] = float(np.mean([o["fresh"] for o in obs_b]))
        if Dp:
            info["realised_fund_life_bp"] = float(frate[(fts > m["launch"]) & (fts <= deliv)].sum())
            i_del = i_of(deliv)
            info["perp_vs_delivery_bp"] = float(1e4 * math.log(T[i_del] / Dp)) if i_del < len(ts) else None
        contracts.append(info)
    # H-XG-18 calendar
    for a_, b_ in zip(syms[:-1], syms[1:], strict=True):
        m1, d1 = fut[a_]
        m2, d2 = fut[b_]
        if not (m1.get("delivery_price")):
            continue
        day = max(m1["launch"], m2["launch"]) + D
        day = day - day % D + 8 * H
        while day <= m1["delivery"] - D:
            j1 = int(np.searchsorted(d1["ts"].to_numpy(), day))
            j2 = int(np.searchsorted(d2["ts"].to_numpy(), day))
            if j1 < d1.height and j2 < d2.height and d1["ts"][j1] == day and d2["ts"][j2] == day:
                F1, F2 = float(d1["c"][j1]), float(d2["c"][j2])
                ok = d1["turnover"][j1] > 0 and d2["turnover"][j2] > 0
                c = 1e4 * math.log(F2 / F1)
                prev = frate[fts < day][-42:]
                n_gap = int(m2["delivery"] // (4 * H) - m1["delivery"] // (4 * H))
                E = float(prev.mean() * n_gap) if len(prev) else float("nan")
                h18 = 2 * 2.0 + 5.5
                if ok and abs(c - E) > h18:
                    side2 = -1 if c - E > 0 else 1
                    k2 = int(np.searchsorted(d2["ts"].to_numpy(), m1["delivery"]))
                    if k2 < d2.height:
                        F2x = float(d2["c"][min(k2, d2.height - 1)])
                        p2 = side2 * 1e4 * math.log(F2x / F2)
                        p1 = -side2 * 1e4 * math.log(m1["delivery_price"] / F1)
                        net = p1 + p2 - (2 * 2.0 + 5.5)
                        rows18.append({"pair": f"{a_}/{b_}", "t": day, "c": c, "E": E, "net": net, "deliv": m1["delivery"]})
                    break
            day += D

    def summ(rows, key="deliv"):
        if not rows:
            return {s: {"n": 0} for s in ("llm_in_sample", "clean_holdout")}
        net = np.array([r["net"] for r in rows])
        t = np.array([r["t"] for r in rows])
        cl = np.array([r[key] for r in rows])
        seg = seg_arr(t)
        o = {}
        for s in ("llm_in_sample", "clean_holdout"):
            k = seg == s
            o[s] = xg.cluster_boot_mean(net[k], cl[k])
        return o

    return {"contracts": contracts, "h17": summ(rows17), "h18": summ(rows18), "h19": summ(rows19),
            "rows17": rows17, "rows18": rows18, "rows19": rows19}


# ------------------------------------------------------------------------------------------------- H-XG-20
def spot_perp_carry(g: pl.DataFrame, fT: dict) -> dict:
    ts = g["ts"].to_numpy()
    S, T = g["S_c"].to_numpy(), g["T_c"].to_numpy()
    ok0 = np.flatnonzero(np.isfinite(S) & np.isfinite(T))
    if len(ok0) == 0:
        return {}
    i0 = ok0[0]
    dt = pl.Series(ts).cast(pl.Datetime("ms", "UTC"))
    is_midnight = ((dt.dt.hour() == 0) & (dt.dt.minute() == 0)).to_numpy()
    first_of_month = (dt.dt.day() == 1).to_numpy() & is_midnight
    idx = np.flatnonzero(is_midnight & (np.arange(len(ts)) >= i0))
    lS, lT = np.log(S), np.log(T)
    fts = np.array(sorted(fT))
    fr = np.array([fT[k] * 1e4 for k in fts])
    rows = []
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        mtm = 1e4 * ((lS[b] - lS[a]) - (lT[b] - lT[a]))
        fund = fr[(fts > ts[a]) & (fts <= ts[b])].sum()  # short perp receives a positive rate
        cost = 24.0 if first_of_month[a] else 0.0
        rows.append((ts[a], mtm, fund, cost))
    arr = np.array(rows)
    net = arr[:, 1] + arr[:, 2] - arr[:, 3]
    seg = seg_arr(arr[:, 0].astype(np.int64))
    out = {"basis_bp_now": float(1e4 * math.log(T[-1] / S[-1])), "first_day": xg.utc(int(ts[i0]))}
    for s in ("llm_in_sample", "clean_holdout", "forward"):
        k = seg == s
        r = xg.nw_mean_test(net[k], 5)
        if k.sum() > 2:
            r.update({"days": int(k.sum()), "carry_bp_day": float(arr[k, 2].mean()), "basis_mtm_bp_day": float(arr[k, 1].mean()),
                      "cost_bp_day": float(arr[k, 3].mean()), "net_pct_per_year": float(net[k].mean() * 365 / 100),
                      "carry_pct_per_year": float(arr[k, 2].mean() * 365 / 100),
                      "sd_bp_day": float(net[k].std())})
        out[s] = r
    spot_perp = 1e4 * np.log(T / S)
    kk = np.isfinite(spot_perp)
    out["perp_over_spot_bp_median"] = float(np.median(spot_perp[kk]))
    return out


# ------------------------------------------------------------------------------------------------- H-XG-24
def usdc_check(g: pl.DataFrame) -> dict:
    ts = g["ts"].to_numpy()
    out = {}
    U = g["U_c"].to_numpy()
    for k_, (pc, pu) in {"XAUT": ("TC", "T"), "PAXG": ("PC", "P")}.items():
        e = 1e4 * np.log(g[f"{pc}_c"].to_numpy() / g[f"{pu}_c"].to_numpy()) + 1e4 * np.log(U)
        ok = fresh(g, pc) & fresh(g, pu) & fresh(g, "U") & np.isfinite(e)
        seg = seg_arr(ts)
        day = xg.day_of(ts)
        r = {}
        for s in ("llm_in_sample", "clean_holdout", "forward"):
            k = ok & (seg == s)
            if k.sum() < 100:
                r[s] = {"n": int(k.sum())}
                continue
            x, dd = e[k], day[k]
            G = len(np.unique(dd))
            u, inv = np.unique(dd, return_inverse=True)
            res = x - x.mean()
            cs = np.bincount(inv, weights=res)
            se = math.sqrt((cs ** 2).sum()) / len(x) * math.sqrt(G / (G - 1))
            from scipy import stats
            t_lo, t_hi = (x.mean() + 3) / se, (x.mean() - 3) / se
            p_lower, p_upper = float(stats.t.sf(t_lo, G - 1)), float(stats.t.cdf(t_hi, G - 1))
            hl = xg.ar1_halflife_boot(x[::5], dd[::5], 5.0, B=500)
            med = float(np.median(x))
            r[s] = {"n": int(k.sum()), "days": G, "mean": float(x.mean()), "se": se, "median": med,
                    "p5": float(np.quantile(x, 0.05)), "p95": float(np.quantile(x, 0.95)),
                    "tost_p": max(p_lower, p_upper), "p_gt3": float(stats.t.sf((x.mean() - 3) / se, G - 1)),
                    "p_ltm3": float(stats.t.cdf((x.mean() + 3) / se, G - 1)), "half_life": hl,
                    "share_abs_dev_gt_round_trip": float((np.abs(x - med) > 20.0).mean())}
        out[k_] = r
    return out


# ------------------------------------------------------------------------------------------------- H-XG-25/26
def events(g: pl.DataFrame, A: xg.Leg, B: xg.Leg, valid: np.ndarray, fA: dict, fB: dict) -> dict:
    ev = pl.read_parquet(ROOT / "data/research/news/events/events.parquet").filter(pl.col("kind").is_in(["cpi", "nfp", "fomc"]))
    ts = g["ts"].to_numpy()
    t0 = ts[0]
    s = 1e4 * np.log(A.c / B.c)
    m, sd = xg.trailing_mean_sd(s, valid, 1440, 720)
    m_ff = pl.Series(m).fill_nan(None).forward_fill().to_numpy()
    evs = [int(x.timestamp() * 1000) for x in ev["scheduled_ts"].to_list()]
    kinds = ev["kind"].to_list()
    evset = {e - e % D for e in evs}
    rows = []
    for te, kd in zip(evs, kinds, strict=True):
        i = (te - t0) // M
        if i - 5 < 0 or i + 130 >= len(ts) or not (ts[0] <= te <= ts[-1]):
            continue
        ve = abs(s[i + 15] - s[i - 5])
        ctrl = []
        dback = 1
        while len(ctrl) < 5 and dback < 15:
            tc = te - dback * D
            dback += 1
            wdc = datetime.fromtimestamp(tc / 1000, UTC).weekday()
            if wdc >= 5 or (tc - tc % D) in evset:
                continue
            ic = (tc - t0) // M
            if ic - 5 >= 0:
                ctrl.append(abs(s[ic + 15] - s[ic - 5]))
        r = {"t": te, "kind": kd, "v": float(ve), "ctrl": float(np.mean(ctrl)) if ctrl else np.nan,
             "dev5": float(s[i + 5] - m_ff[i + 5])}
        # H-XG-26 trade
        j = i + 5
        if np.isfinite(r["dev5"]) and abs(r["dev5"]) >= xg.HURDLE["s1"]:
            side = -int(np.sign(r["dev5"]))
            fl = xg.two_leg_fill(A, B, j, side)
            if fl is not None:
                t_in, px_in, mk_in = fl
                t_exit = i + 125
                for u in range(t_in + 1, i + 126):
                    if np.isfinite(m_ff[u]) and side * (s[u] - m_ff[u]) >= 0:
                        t_exit = u
                        break
                t_out, px_out, mk_out = xg.two_leg_exit(A, B, t_exit, side)
                tr = xg.trade_pnl(xg.Trade(side, j, t_in, t_out, px_in, px_out, mk_in, mk_out), A, B, ts, fA, fB)
                r["net"] = tr.net
        rows.append(r)
    rows = [r_ for r_ in rows if np.isfinite(r_["v"])]  # events with both legs listed (s1 exists from 2026-03-09)
    df = pl.DataFrame(rows)
    seg = seg_arr(df["t"].to_numpy())
    out = {"rows": rows}
    for sname in ("llm_in_sample", "clean_holdout", "forward"):
        k = seg == sname
        if k.sum() == 0:
            continue
        v, c = df["v"].to_numpy()[k], df["ctrl"].to_numpy()[k]
        q = np.isfinite(c)
        rr = xg.cluster_boot_ratio(v[q], c[q], np.arange(q.sum()), null=1.0)
        nets = np.array([r_.get("net", np.nan) for r_, kk in zip(rows, k, strict=True) if kk])
        nets = nets[np.isfinite(nets)]
        out[sname] = {"events": int(k.sum()), "ratio": rr, "mean_v": float(v.mean()), "mean_ctrl": float(np.nanmean(c)),
                      "h26": xg.cluster_boot_mean(nets, np.arange(len(nets)))}
    return out


# ------------------------------------------------------------------------------------------------- H-XG-27
def liquidations(g: pl.DataFrame, A: xg.Leg, B: xg.Leg, valid: np.ndarray) -> dict:
    import glob
    fs = glob.glob(str(ROOT / "data/lake/liquidations/**/*.parquet"), recursive=True)
    if not fs:
        return {"note": "no liquidation record"}
    lq = pl.scan_parquet(fs).filter(pl.col("symbol") == "XAUTUSDT").select(
        (pl.col("event_ts").cast(pl.Int64) // M * M).alias("ts"), (pl.col("price") * pl.col("size")).alias("usd")).collect()
    if lq.height == 0:
        return {"note": "no XAUTUSDT liquidations in the record"}
    ts = g["ts"].to_numpy()
    t0 = ts[0]
    rec0, rec1 = int(lq["ts"].min()), int(lq["ts"].max())
    per = lq.group_by("ts").agg(pl.col("usd").sum()).sort("ts")
    i0, i1 = (rec0 - t0) // M, (rec1 - t0) // M
    notional = np.zeros(len(ts))
    idx = ((per["ts"].to_numpy() - t0) // M).astype(int)
    ok = (idx >= 0) & (idx < len(ts))
    notional[idx[ok]] = per["usd"].to_numpy()[ok]
    s = 1e4 * np.log(A.c / B.c)
    m, _ = xg.trailing_mean_sd(s, valid, 1440, 720)
    m = pl.Series(m).fill_nan(None).forward_fill().to_numpy()
    dev = np.abs(s - m)
    rows = []
    for i in range(i0 + 2 * 1440, min(i1, len(ts) - 32) + 1):  # >= 2 days of record before (implementation choice)
        if notional[i] < 100_000:
            continue
        lo = max(i0, i - 7 * 1440)
        thr = np.quantile(notional[lo:i], 0.99)
        if notional[i] < thr:
            continue
        if rows and i - rows[-1]["i"] < 30:
            continue  # one cascade per 30 minutes
        d1 = dev[i + 1]
        ctrl = [dev[i + 1 - k * 1440] for k in range(1, 6) if i + 1 - k * 1440 >= 0 and np.isfinite(dev[i + 1 - k * 1440])]
        halved = bool(np.any(dev[i + 2:i + 32] <= d1 / 2)) if np.isfinite(d1) else False
        rows.append({"i": i, "t": xg.utc(int(ts[i])), "usd": float(notional[i]), "thr": float(thr), "dev1": float(d1),
                     "ctrl": float(np.mean(ctrl)) if ctrl else None, "halved30": halved})
    exc = np.array([r_["dev1"] - r_["ctrl"] for r_ in rows if r_["ctrl"] is not None])
    hv = np.array([r_["halved30"] for r_ in rows])
    return {"record": [xg.utc(rec0), xg.utc(rec1)], "liquidations": int(lq.height), "cascades": len(rows),
            "excess": xg.cluster_boot_mean(exc, np.arange(len(exc))), "halving_share": float(hv.mean()) if len(hv) else None,
            "halving_p_gt": xg.binom_p_gt(int(hv.sum()), len(hv)), "rows": rows,
            "note": "threshold = max($100k, trailing 7-day p99 of minute notional incl. zero minutes, >= 2 days of record)"}


# ------------------------------------------------------------------------------------------------- vol regime
def vol_regime(g: pl.DataFrame, sess: np.ndarray) -> dict:
    ts = g["ts"].to_numpy()
    xi = g["Xi_c"].to_numpy()
    ti = g["Ti_c"].to_numpy()
    _, _, sday = xg.ny_parts(ts)
    px = np.where(np.isfinite(xi), xi, ti)
    df = pl.DataFrame({"d": sday, "p": px, "s": sess | ~np.isfinite(xi), "ts": ts}).filter(pl.col("s"))
    dd = df.group_by("d").agg(pl.col("p").last(), pl.col("ts").last()).sort("d")
    r = np.diff(np.log(dd["p"].to_numpy()))
    vol = pl.Series(r).rolling_std(20).to_numpy() * math.sqrt(252) * 100
    tsd = dd["ts"].to_numpy()[1:]
    seg = seg_arr(tsd)
    ins = vol[(seg == "llm_in_sample") & np.isfinite(vol)]
    q1, q2 = np.quantile(ins, [1 / 3, 2 / 3])
    terc = np.where(vol <= q1, "low", np.where(vol <= q2, "mid", "high"))
    terc = np.where(np.isfinite(vol), terc, "na")
    return {"q1": float(q1), "q2": float(q2), "now_vol_pct": float(vol[-1]), "now_tercile": str(terc[-1]),
            "_ts": tsd.tolist(), "_terc": terc.tolist(), "_vol": vol.tolist()}


def tercile_of(vr: dict, t: np.ndarray) -> np.ndarray:
    tsd = np.array(vr["_ts"])
    terc = np.array(vr["_terc"])
    j = np.searchsorted(tsd, t, side="right") - 1
    return np.where(j >= 0, terc[np.clip(j, 0, len(terc) - 1)], "na")


# ------------------------------------------------------------------------------------------------- run
def run(out_dir: Path) -> int:
    rest_dir = out_dir / "rest"
    log("loading")
    g = load_master(rest_dir)
    log(f"master {g.height} rows x {g.width} cols, {g.estimated_size('mb'):.0f} MB")
    fX, fT, fP = (funding_dict(rest_dir, s) for s in ("XAUUSDT", "XAUTUSDT", "PAXGUSDT"))
    R: dict = {"generated": datetime.now(UTC).isoformat(timespec="seconds"), "data_end": xg.utc(int(g["ts"][-1]))}
    sess, cal = session_mask(g)
    ts = g["ts"].to_numpy()
    xstart = int(pl.read_parquet(rest_dir / "XAUUSDT_last.parquet")["ts"].min())
    has_x = ts >= xstart
    R["session"] = {"calendar_open_share": float(cal[has_x].mean()), "session_share": float(sess[has_x].mean()),
                    "flagged_holiday_minutes": int((cal & ~sess & has_x).sum())}
    vr = vol_regime(g, sess)
    R["vol_regime"] = {k: v for k, v in vr.items() if not k.startswith("_")}
    legs = {"T": leg(g, "T", "XAUTUSDT"), "X": leg(g, "X", "XAUUSDT"), "P": leg(g, "P", "PAXGUSDT")}
    fr = {"T": fT, "X": fX, "P": fP}
    fz = {"T": fresh(g, "T"), "X": fresh(g, "X"), "P": fresh(g, "P")}
    spec = {"s1": ("T", "X", True), "s2": ("P", "T", False), "s3": ("P", "X", True)}
    # H-XG-1 / 21
    R["level"] = {}
    for sp, (a, b, use_sess) in spec.items():
        s = 1e4 * np.log(legs[a].c / legs[b].c)
        valid = fz[a] & fz[b] & (sess if use_sess else np.ones(len(ts), bool)) & has_x if sp != "s2" else fz[a] & fz[b]
        R["level"][sp] = stationarity(g, s, valid, use_sess)
        log(f"level {sp}: clean share {R['level'][sp]['clean_holdout']['share']}")
    # closed-hours stationarity of s1 (descriptive)
    s1 = 1e4 * np.log(legs["T"].c / legs["X"].c)
    R["level"]["s1_closed_hours"] = stationarity(g, s1, fz["T"] & fz["X"] & ~cal & has_x, False)
    # H-XG-2 / 22 (+ sensitivities)
    R["mr"] = {}
    for sp, (a, b, use_sess) in spec.items():
        valid = fz[a] & fz[b] & ((sess & has_x) if use_sess else np.ones(len(ts), bool))
        if sp == "s3":
            valid &= has_x
        A, B = legs[a], legs[b]
        res = {}
        variants = {"primary": {}}
        if sp == "s1":
            variants.update({"all_taker": {"mode": "taker"}, "z1.5": {"z_in": 1.5}, "z2.5": {"z_in": 2.5},
                             "w240": {"window": 240, "min_n": 120, "max_hold": 240},
                             "w4320": {"window": 4320, "min_n": 2160, "max_hold": 4320}, "zstop4": {"z_stop": 4.0},
                             "xau_maker0": {"maker_ov": {"XAUUSDT": 0.0, "XAUTUSDT": 2.0}},
                             "xaut_taker2.75": {"taker_ov": {"XAUUSDT": 2.75, "XAUTUSDT": 2.75}}})
        for vn, kw in variants.items():
            tr = xg.simulate_spread_rule(ts, A, B, valid, hurdle=xg.HURDLE[sp], fundA=fr[a], fundB=fr[b], **kw)
            res[vn] = summarize_trades(tr, ts)
            if vn == "primary":
                tsig = np.array([ts[t.t_sig] for t in tr])
                net = np.array([t.net for t in tr])
                te = tercile_of(vr, tsig) if len(tsig) else np.array([])
                res["by_vol_tercile"] = {q: {"n": int((te == q).sum()), "mean_net": float(net[te == q].mean()) if (te == q).any() else None}
                                         for q in ("low", "mid", "high")}
                res["_trades"] = [{"t": xg.utc(int(ts[t.t_sig])), "side": t.side, "gross": round(t.gross, 2), "fees": round(t.fees, 2),
                                   "fund": round(t.fund, 2), "net": round(t.net, 2), "hold_h": round((ts[t.t_out] - ts[t.t_in]) / H, 2),
                                   "reason": t.reason} for t in tr]
            log(f"mr {sp} {vn}: clean n={res[vn]['clean_holdout'].get('n')} mean={res[vn]['clean_holdout'].get('mean')}")
        # 24/7 and mark-price sensitivities for s1
        if sp == "s1":
            v247 = fz[a] & fz[b] & has_x
            res["all_minutes"] = summarize_trades(xg.simulate_spread_rule(ts, A, B, v247, hurdle=12.25, fundA=fT, fundB=fX), ts)
            Am, Bm = leg(g, "Tm", "XAUTUSDT"), leg(g, "Xm", "XAUUSDT")
            res["mark_price"] = summarize_trades(xg.simulate_spread_rule(ts, Am, Bm, valid, hurdle=12.25, fundA=fT, fundB=fX), ts)
        R["mr"][sp] = res
    # H-XG-3
    R["decomp"] = decomposition(g, sess & has_x)
    log("decomp done")
    # H-XG-4
    R["hour"] = hour_profile_wf(g, legs["T"], legs["X"], fz["T"] & fz["X"] & sess & has_x, fT, fX, 12.25)
    log("hour profile done")
    # H-XG-5 / 23 / 6
    R["carry"] = {"s1": carry_sign(fT, fX), "s2": carry_sign(fP, fT)}
    R["carry_trade"] = carry_trade(g, legs["T"], legs["X"], fT, fX, xstart)
    daily = R["carry_trade"].pop("_daily")
    te = tercile_of(vr, np.array(daily["day"], dtype=np.int64))
    nd = np.array(daily["net"])
    R["carry_trade"]["by_vol_tercile"] = {q: {"days": int((te == q).sum()), "mean_net_bp_day": float(nd[te == q].mean()) if (te == q).any() else None}
                                          for q in ("low", "mid", "high")}
    log("carry done")
    # H-XG-7
    R["preprint"] = {"XAUUSDT": preprint(g, "X", fX), "XAUTUSDT": preprint(g, "T", fT), "PAXGUSDT": preprint(g, "P", fP)}
    # H-XG-8..11
    R["closed"] = closed_hours(g, sess, fT, fX)
    log("closed hours done")
    # H-XG-17..19
    try:
        R["dated"] = dated(g, rest_dir, fT)
    except FileNotFoundError as e:
        R["dated"] = {"error": str(e)}
    log("dated done")
    # H-XG-20
    R["spot_carry"] = spot_perp_carry(g, fT)
    # H-XG-24
    R["usdc"] = usdc_check(g)
    # H-XG-25/26
    R["events"] = events(g, legs["T"], legs["X"], fz["T"] & fz["X"] & sess & has_x, fT, fX)
    R["liq"] = liquidations(g, legs["T"], legs["X"], fz["T"] & fz["X"] & sess & has_x)
    log("events done")
    # descriptive context
    R["context"] = context(g, rest_dir, fX, fT, fP, sess, has_x)
    (out_dir / "stage1.json").write_text(json.dumps(R, indent=1, default=_js))
    log("wrote stage1.json")
    return 0


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def context(g, rest_dir, fX, fT, fP, sess, has_x) -> dict:
    ts = g["ts"].to_numpy()
    seg = seg_arr(ts)
    out = {}
    for nm, pre in (("XAUUSDT", "X"), ("XAUTUSDT", "T"), ("PAXGUSDT", "P")):
        to = g[f"{pre}_turnover"].to_numpy()
        day = xg.day_of(ts)
        dto = pl.DataFrame({"d": day, "to": to, "seg": seg}).group_by("d", "seg").agg(pl.col("to").sum())
        out[nm] = {s: float(dto.filter((pl.col("seg") == s) & (pl.col("to") > 0))["to"].median() or 0) for s in ("llm_in_sample", "clean_holdout")}
        out[nm]["fresh_minute_share_clean"] = float((to[seg == "clean_holdout"] > 0).mean())
    for nm, f in (("XAUUSDT", fX), ("XAUTUSDT", fT), ("PAXGUSDT", fP)):
        tsf = np.array(sorted(f))
        r = np.array([f[k] * 1e4 for k in tsf])
        sg = seg_arr(tsf)
        out[f"{nm}_funding"] = {s: {"prints": int((sg == s).sum()), "mean_bp": float(r[sg == s].mean()) if (sg == s).any() else None,
                                    "share_pos": float((r[sg == s] > 0).mean()) if (sg == s).any() else None,
                                    "ann_pct": float(r[sg == s].mean() * 6 * 365 / 100) if (sg == s).any() else None}
                                for s in ("llm_in_sample", "clean_holdout")}
        wk = pl.Series(tsf).cast(pl.Datetime("ms", "UTC")).dt.weekday().to_numpy()
        out[f"{nm}_funding"]["weekend_prints_share"] = float(np.isin(wk, (6, 7)).mean())
    for nm in ("XAUUSDT", "XAUTUSDT", "PAXGUSDT"):
        p = rest_dir / f"{nm}_oi.parquet"
        if p.exists():
            oi = pl.read_parquet(p)
            out[f"{nm}_oi_last"] = float(oi["oi"][-1]) if oi.height else None
    return out


def reopen(out_dir: Path, start: str, end: str) -> int:
    print("use scripts/xg_reopen.py")
    return 1
