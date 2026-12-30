"""BOOKXR run (block BOOKXR as registered; code frozen at the premise D-BOOKXR-P).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name bookxr --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookxr.run [corr17 volx ddl futcost verdicts]

Refuses to run without premise.json all_pass (RB-1) or when a frozen input's sha256 changed since the premise.
"""

from __future__ import annotations

import gc
import math
import sys
import time

import numpy as np
import pandas as pd

from . import common as C
from . import data as D

# ---- D-DDMETH-LONG (fixed before any statistic)
DDL_SERIES = ("SPX", "NDX", "DX")
DDL_TRAIL_D, DDL_H_D = 1096, 182               # calendar days (rows are the series' own trading days inside those spans)
DDL_LEVELS = (0.90, 0.95, 0.97, 0.99, 0.998)
DDL_METHODS = ("A", "B", "B10", "BPW", "E")
DDL_NSIM = 1000
DDL_VOL_WIN = 63
DDL_TREND_LB = 252
DDL_ERAS = (("1935-1969", 1935, 1969), ("1970-1989", 1970, 1989), ("1990-2007", 1990, 2007))

# ---- D-FUTCOST-AR
FC_ERAS = (("2005-2012", "2005-01-01", "2012-12-31"), ("2013-2020", "2013-01-01", "2020-12-31"), ("2021-2026H1", "2021-01-01", "2026-06-30"),
           ("HO", "2026-07-01", "2026-12-22"))
FC_MULTS = (1.0, 1.5, 2.0)


def _inputs_unchanged(pr: dict) -> dict:
    from .premise import inputs

    now = inputs()
    return {k: [v, now.get(k)] for k, v in (pr.get("inputs") or {}).items() if now.get(k) != v}


def _start() -> dict:
    pr = C.gate()
    ch = _inputs_unchanged(pr)
    if ch:
        raise SystemExit(f"BOOKXR: frozen inputs changed since the premise: {sorted(ch)}")
    return pr


# ================================================================================================ REP-V1CP-CORR17
def corr17() -> dict:
    from .premise import corr17_frame

    _start()
    df = corr17_frame()
    is_ = df.loc[C.IS17[0]:C.IS17[1]]
    ho = df.loc[C.HO17[0]:C.HO17[1]]
    br = df.loc[C.BRIDGE[0]:C.BRIDGE[1]]

    def pair(x, a, b, seed, **k):
        y = x[[a, b]].dropna()
        return C.corr_equiv(y[a].to_numpy(), y[b].to_numpy(), seed=seed, **k) | {"first": str(y.index.min().date()), "last": str(y.index.max().date())}

    prim = pair(is_, "spot", "fut", C.SEED + 1)
    hoc = pair(ho, "perp", "fut", C.SEED + 2)
    arms = {"raw_streams": pair(is_, "spot_raw", "fut_raw", C.SEED + 3), "btc_ewmac": pair(is_, "btc", "fut", C.SEED + 4),
            "fut_trading_days": pair(is_[is_["fut_raw"] != 0], "spot", "fut", C.SEED + 5),
            "split_2017_2019": pair(is_.loc[:"2019-12-31"], "spot", "fut", C.SEED + 6), "split_2020": pair(is_.loc["2020-01-01":], "spot", "fut", C.SEED + 7),
            "bridge_perp_2021_2026H1": pair(br, "perp", "fut", C.SEED + 8), "bridge_spot_2021_2026H1": pair(br.loc[:"2026-07-31"], "spot", "fut", C.SEED + 9)}
    y = is_[["spot", "fut", "vix"]].dropna()
    from scipy.stats import spearmanr

    arms["spearman"] = float(spearmanr(y["spot"], y["fut"]).statistic)
    v = y[y["vix"] > C.VIX_BAR]
    if len(v) >= 10:
        r = float(np.corrcoef(v["spot"], v["fut"])[0, 1])
        z, se = math.atanh(r), 1 / math.sqrt(len(v) - 3)
        arms["vix_gt_30_days"] = {"n": int(len(v)), "r": r, "fisher95": [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)], "months": sorted({str(d)[:7] for d in v.index})}
    w = is_[["spot", "fut"]].dropna().resample("W-SUN").agg(["sum", "count"])
    full = w[("spot", "count")] == 7
    W = pd.DataFrame({"c": w[("spot", "sum")], "f": w[("fut", "sum")]})[full]
    arms["weekly_sums"] = C.corr_equiv(W["c"].to_numpy(), W["f"].to_numpy(), block=4, seed=C.SEED + 10) | {"weeks": int(len(W))}
    vi, vh, ov = C.std_verdict(prim["pass"], prim["contra"], hoc["pass"], hoc["contra"])
    out = {"primary_IS": prim, "HO": hoc, "arms": arms, "verdicts": {"llm_in_sample": vi, "clean_holdout": vh, "overall": ov},
           "decisive_p": prim["decisive_p"], "decisive_p_analytic": prim["decisive_p_analytic"], "decisive_p_ho": hoc["decisive_p"]}
    C.save("res_corr17.json", out)
    C.log(f"[corr17] IS r {prim['r']:+.3f} {prim['ci90_hac']} / {prim['ci90_boot']} pass {prim['pass']}; HO r {hoc['r']:+.3f} pass {hoc['pass']}; {vi} / {vh} / {ov}")
    return out


# ================================================================================================ AUD-V1CP-VOLX
def volx() -> dict:
    from ai_trader.research.ideation14 import book as IB

    _start()
    bd = D.book_daily()
    an, _ = IB.analog_parts(0.0)
    an = an.copy()
    an.index = pd.DatetimeIndex(an.index)
    books = {"v1cP": bd["v1cP"], "analog": an}
    cells = {}
    for i, (name, s) in enumerate(books.items()):
        for j, (e, (a, b)) in enumerate((("A", C.ERA_A), ("B", C.ERA_B), ("HO", C.HO_V))):
            x = s.loc[a:b].dropna()
            if name == "analog":
                x = x.loc[x[x != 0].index.min():] if (x != 0).any() else x
            cells[f"{name}_{e}"] = C.vol_ratio_test(x.to_numpy(), x.index, seed=C.SEED + 20 + 3 * i + j) | {"first": str(x.index.min().date()), "last": str(x.index.max().date())}
    is_cells = [cells[k] for k in ("v1cP_A", "v1cP_B", "analog_A", "analog_B")]
    ho_cells = [cells[k] for k in ("v1cP_HO", "analog_HO")]
    is_pass, is_contra = all(c["pass"] for c in is_cells), any(c["contra"] for c in is_cells)
    ho_pass, ho_contra = all(c["pass"] for c in ho_cells), any(c["contra"] for c in ho_cells)
    vi, vh, ov = C.std_verdict(is_pass, is_contra, ho_pass, ho_contra)
    arms = {"v1c_with_TRB": {e: C.vol_ratio_test(bd["v1c"].loc[a:b].to_numpy(), bd["v1c"].loc[a:b].index, seed=C.SEED + 40 + k)
                             for k, (e, (a, b)) in enumerate((("A", C.ERA_A), ("B", C.ERA_B), ("HO", C.HO_V)))}}
    from ai_trader.research.bookfwd import common as BF

    arms["block10_circular"] = {k: BF.vol_test(books[k.split("_")[0]].loc[a:b].dropna().to_numpy(), block=10, seed=C.SEED + 50 + n)
                                for n, (k, (a, b)) in enumerate((("v1cP_A", C.ERA_A), ("v1cP_B", C.ERA_B), ("analog_A", C.ERA_A), ("analog_B", C.ERA_B)))}
    for k in arms["block10_circular"]:
        arms["block10_circular"][k] = {q: arms["block10_circular"][k].get(q) for q in ("n", "ratio", "boot", "verdict")}
    arms["per_year"] = {name: {int(y): float(g.std(ddof=1) * C.ANN / C.TGT) for y, g in s.loc["2021-01-01":"2026-12-22"].dropna().groupby(s.loc["2021-01-01":"2026-12-22"].dropna().index.year)}
                        for name, s in books.items()}
    p_is = max(c["decisive_p"] for c in is_cells)
    pa_is = max(c["decisive_p_analytic"] for c in is_cells)
    out = {"cells": cells, "arms": arms, "verdicts": {"llm_in_sample": vi, "clean_holdout": vh, "overall": ov}, "decisive_p": p_is, "decisive_p_analytic": pa_is,
           "decisive_p_ho": max(c["decisive_p"] for c in ho_cells)}
    C.save("res_volx.json", out)
    C.log(f"[volx] " + ", ".join(f"{k} {v['ratio']:.3f} {v['ci90_boot']}" for k, v in cells.items()) + f"; {vi} / {vh} / {ov}")
    return out


# ================================================================================================ D-DDMETH-LONG
def ddl_streams(unit: str = "vol") -> dict[str, pd.Series]:
    """Six daily streams on each series' own trading days: the index (simple close-to-close return) and its 12-month trend
    (sign of the trailing 252-row log return known at t, earning the t+1 return). unit 'vol': ex-ante scaled to 10 % a year
    (trailing 63-row sd lagged one row, floors 0.25 x its expanding median and 0.5 x the expanding sd; BOOKX's floors on rows);
    unit 'raw': unscaled."""
    out = {}
    for name in DDL_SERIES:
        c = D.index_close(name)
        r = c.pct_change().dropna()
        lr = np.log(c)
        pos = np.sign(lr - lr.shift(DDL_TREND_LB)).shift(1).reindex(r.index)
        tr = (pos * r).dropna()
        for sid, x in ((name, r), (f"{name}_TSMOM12", tr)):
            if unit == "vol":
                s = x.rolling(DDL_VOL_WIN, min_periods=DDL_VOL_WIN // 2).std().shift(1)
                med = s.expanding(min_periods=1).median()
                allv = x.expanding(min_periods=DDL_VOL_WIN // 2).std().shift(1)
                sf = np.fmax(np.fmax(s, 0.25 * med), 0.5 * allv.fillna(0.0))
                x = (x * (0.10 / math.sqrt(252)) / sf.where(sf > 0)).dropna()
            out[sid] = x
    return out


def ddl_origins() -> list[pd.Timestamp]:
    return [pd.Timestamp(f"{y}-{m:02d}-01") for y in range(1935, 2008) for m in (1, 7)]


def ddl_counts() -> dict:
    out = {}
    for unit in ("vol", "raw"):
        S = ddl_streams(unit)
        u = {}
        for sid, x in S.items():
            ok = [o for o in ddl_origins() if x.index[0] <= o - pd.Timedelta(days=DDL_TRAIL_D) and x.index[-1] >= o + pd.Timedelta(days=DDL_H_D)]
            yrs = x.index.year
            u[sid] = {"first": str(x.index[0].date()), "last": str(x.index[-1].date()), "rows": int(len(x)), "origins": len(ok),
                      "first_origin": str(ok[0].date()) if ok else None, "zero_return_share_pre1990": float((x[yrs < 1990] == 0).mean()) if (yrs < 1990).any() else None}
        out[unit] = {"streams": u, "pairs": int(sum(v["origins"] for v in u.values()))}
    return out


def _pidx(n: int, h: int, block: float, cache: dict) -> np.ndarray:
    from ai_trader.research.v1ch import odds as OD

    k = (n, h, float(block))
    if k not in cache:
        cache[k] = OD.path_idx(n, h, DDL_NSIM, block=block, seed=C.SEED + 60)
    return cache[k]


def ddl_pairs(unit: str = "vol") -> pd.DataFrame:
    from numpy.lib.stride_tricks import sliding_window_view

    from ai_trader.research.ideation14 import book as IB
    from ai_trader.research.killfut import ddmeth as DM

    S = ddl_streams(unit)
    cache: dict = {}
    rng_e = np.random.default_rng(C.SEED + 61)
    rows = []
    for sid, x in S.items():
        for o in ddl_origins():
            lo, hi = o - pd.Timedelta(days=DDL_TRAIL_D), o + pd.Timedelta(days=DDL_H_D)
            if x.index[0] > lo or x.index[-1] < hi:
                continue
            tr = x.loc[lo:o - pd.Timedelta(days=1)].to_numpy(float)
            fw = x.loc[o:hi - pd.Timedelta(days=1)].to_numpy(float)
            h = len(fw)
            if len(tr) < 2 * h or h < 60 or (tr <= -1).any() or (fw <= -1).any():
                continue
            real = float(IB._wdd(fw))
            dists = {"A": IB._wdd(sliding_window_view(tr, h)), "B": IB._wdd(tr[_pidx(len(tr), h, 20.0, cache)]),
                     "B10": IB._wdd(tr[_pidx(len(tr), h, 10.0, cache)])}
            pb = DM.pw_block(tr)
            dists["BPW"] = IB._wdd(tr[_pidx(len(tr), h, float(pb), cache)])
            mu, sd = float(tr.mean()), float(tr.std(ddof=1))
            dists["E"] = IB._wdd(mu + sd * rng_e.standard_normal((DDL_NSIM, h)))
            row = {"sid": sid, "series": sid.split("_")[0], "kind": "trend" if "TSMOM" in sid else "index", "origin": o, "n_trail": len(tr), "h": h,
                   "real": real, "pw_block": pb, "trail_sharpe": mu / sd * math.sqrt(252) if sd > 0 else np.nan}
            for m, dv in dists.items():
                for lv in DDL_LEVELS:
                    row[f"q{lv:g}_{m}"] = float(np.quantile(dv, lv))
                row[f"pit_{m}"] = float(np.mean(dv < real))
            rows.append(row)
        if len(cache) > 400:
            cache.clear()
            gc.collect()
    P = pd.DataFrame(rows)
    P.to_parquet(C.guard(C.OUT / f"ddl_pairs_{unit}.parquet"))
    return P


def ddl_shares(P: pd.DataFrame, col: str, B: int = 2000, seed: int = C.SEED + 62) -> dict:
    """Pooled share and the stream-weighted share (each of the six streams counts once) with an origin-cluster bootstrap 95 %
    interval (origins resampled with replacement; every pair of a drawn origin enters)."""
    P = P.copy()
    P["e"] = P[col].astype(float)
    origins = sorted(P["origin"].unique())
    sids = sorted(P["sid"].unique())
    oi = {o: i for i, o in enumerate(origins)}
    si = {s: i for i, s in enumerate(sids)}
    N = np.zeros((len(origins), len(sids)))
    E = np.zeros((len(origins), len(sids)))
    for (o, s), g in P.groupby(["origin", "sid"]):
        N[oi[o], si[s]] = len(g)
        E[oi[o], si[s]] = g["e"].sum()

    def sw(Nn, Ee):
        n, e = Nn.sum(0), Ee.sum(0)
        ok = n > 0
        return float(np.mean(e[ok] / n[ok])) if ok.any() else float("nan")

    rng = np.random.default_rng(seed)
    bs, bp = [], []
    for _ in range(B):
        k = rng.integers(0, len(origins), len(origins))
        Nn, Ee = N[k].copy(), E[k].copy()
        bs.append(sw(Nn, Ee))
        bp.append(Ee.sum() / Nn.sum())
    return {"pairs": int(len(P)), "origins": len(origins), "pooled": float(P["e"].mean()), "pooled_ci95": [float(np.nanpercentile(bp, 2.5)), float(np.nanpercentile(bp, 97.5))],
            "stream_weighted": sw(N, E), "stream_weighted_ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
            "by_stream": {s: {"n": int(N[:, si[s]].sum()), "share": float(E[:, si[s]].sum() / N[:, si[s]].sum())} for s in sids}}


def ddl_summarise() -> dict:
    out = {"id": "D-DDMETH-LONG", "levels": list(DDL_LEVELS), "methods": list(DDL_METHODS), "units": {}}
    for unit in ("vol", "raw"):
        P = pd.read_parquet(C.OUT / f"ddl_pairs_{unit}.parquet")
        u = {"pairs": int(len(P)), "streams": int(P["sid"].nunique()), "pw_block": {q: float(P["pw_block"].quantile(q)) for q in (0.1, 0.5, 0.9)}, "methods": {}}
        for m in DDL_METHODS:
            mo = {}
            for lv in DDL_LEVELS:
                col = f"ex_{lv:g}_{m}"
                P[col] = P["real"] > P[f"q{lv:g}_{m}"]
                s = ddl_shares(P, col)
                s["nominal"] = round(1 - lv, 4)
                s["by_era"] = {}
                for name, y0, y1 in DDL_ERAS:
                    g = P[(P["origin"].dt.year >= y0) & (P["origin"].dt.year <= y1)]
                    s["by_era"][name] = {"pairs": int(len(g)), "share": float(g[col].mean()) if len(g) else None}
                s["by_kind"] = {k: {"pairs": int(len(g)), "share": float(g[col].mean())} for k, g in P.groupby("kind")}
                s["median_real_over_threshold"] = float(np.median(P["real"] / P[f"q{lv:g}_{m}"]))
                mo[f"p{lv * 100:g}"] = s
            pit = P[f"pit_{m}"].to_numpy()
            nom = np.array([0.50, 0.25, 0.10, 0.05, 0.01])
            obs = np.array([float(np.mean(pit > 1 - a)) for a in nom])
            b, a = np.polyfit(nom, obs, 1)
            mo["calibration"] = {"nominal": nom.tolist(), "observed": obs.tolist(), "slope": float(b), "intercept": float(a)}
            mo["median_p95_threshold"] = float(np.median(P[f"q0.95_{m}"]))
            u["methods"][m] = mo
        out["units"][unit] = u
    ref = C.R / "killfut" / "D-DDMETH.json"
    if ref.exists():
        import json

        d = json.loads(ref.read_text(encoding="utf-8"))
        out["bookx_2008_2026_reference"] = {m: {k: d["methods"][m]["levels"][k]["family_weighted"] for k in ("p90", "p95", "p99")} for m in ("A", "B", "B10", "BPW", "E")}
    out["result"] = "descriptive"
    C.save("res_ddl.json", out)
    return out


def ddl() -> dict:
    _start()
    for unit in ("vol", "raw"):
        t0 = time.time()
        P = ddl_pairs(unit)
        C.log(f"[ddl] {unit}: {len(P)} pairs ({time.time() - t0:.0f}s)")
    return ddl_summarise()


# ================================================================================================ D-FUTCOST-AR
def fc_markets() -> dict:
    """Tier-F futures of trendsr.data.UNIVERSE with daily OHLC; 'kept' = D-FUT-OHLC's kept list (primary), all = arm."""
    import json

    from ai_trader.research.trendsr import data as TD

    ohlc = json.loads((C.R / "ideation13" / "D-FUT-OHLC.json").read_text(encoding="utf-8"))
    kept = {k for k, v in ohlc["markets"].items() if not v.get("drop")} - set(ohlc["dropped"])
    out = {}
    for code, (tk, _cls, tier, ccy, mult, tick, *_r) in TD.UNIVERSE.items():
        if tk is None or tier != "F":
            continue
        out[code] = {"ticker": tk, "ccy": ccy, "mult": float(mult), "tick": float(tick), "kept": code in kept}
    return out


def fc_frame(code: str, meta: dict) -> pd.DataFrame | None:
    from ai_trader.research.trendsr import data as TD

    px = TD.load_px(meta["ticker"])
    if px is None:
        return None
    px = px[["open", "high", "low", "close"]].astype(float).loc["2005-01-01":]
    rf = TD.roll_frame(code, mode="cal")
    roll = rf["roll"].reindex(px.index).fillna(False).astype(bool) if rf is not None and "roll" in rf else pd.Series(False, index=px.index)
    px["roll"] = roll
    bad = (px.high < px[["open", "close"]].max(axis=1)) | (px.low > px[["open", "close"]].min(axis=1)) | (px.low <= 0)
    px["degenerate"] = px.high <= px.low
    px["inconsistent"] = bad
    return px


def ar_cs(px: pd.DataFrame) -> pd.DataFrame:
    """Two-day estimators on consecutive clean rows (no roll on t or t+1, consistent and non-degenerate both days).
    Abdi-Ranaldo (2017): s2 = 4 (c_t - eta_t)(c_t - eta_{t+1}), eta = (ln H + ln L) / 2, c = ln close; s = sqrt(max(s2, 0)).
    Corwin-Schultz (2012) with their overnight adjustment: beta = sum_{t,t+1} ln(H/L)^2, gamma = ln(max H / min L)^2 over the two
    days, alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2)), S = 2 (e^alpha - 1) / (1 + e^alpha),
    negative S set to 0. Half-spreads are s / 2 and S / 2."""
    h, l, c = px["high"].to_numpy(), px["low"].to_numpy(), px["close"].to_numpy()
    ok = (~px["roll"].to_numpy()) & (~px["degenerate"].to_numpy()) & (~px["inconsistent"].to_numpy())
    eta = (np.log(h) + np.log(l)) / 2
    lc = np.log(c)
    s2 = 4 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])
    h2, l2 = h[1:].copy(), l[1:].copy()
    up = l2 > c[:-1]
    dn = h2 < c[:-1]
    adj_up = np.where(up, l2 - c[:-1], 0.0)
    adj_dn = np.where(dn, c[:-1] - h2, 0.0)
    h2, l2 = h2 - adj_up + adj_dn, l2 - adj_up + adj_dn
    beta = np.log(h[:-1] / l[:-1]) ** 2 + np.log(h2 / l2) ** 2
    gamma = np.log(np.maximum(h[:-1], h2) / np.minimum(l[:-1], l2)) ** 2
    k = 3 - 2 * math.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    S = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    pair_ok = ok[:-1] & ok[1:]
    return pd.DataFrame({"s2_ar": s2, "s_ar": np.sqrt(np.maximum(s2, 0.0)), "S_cs": np.maximum(S, 0.0), "S_cs_raw": S, "ok": pair_ok,
                         "close": c[:-1]}, index=px.index[:-1])


def model_cost_bps(close: np.ndarray, meta: dict, fx: np.ndarray | None = None) -> np.ndarray:
    """V11's modelled cost per side (trendsr.run.set_costs 'base': one tick x multiplier + USD 2.50 commission), in bp of notional."""
    fx = np.ones_like(close) if fx is None else fx
    return 1e4 * (meta["tick"] * meta["mult"] * fx + 2.5) / (close * meta["mult"] * fx)


def fc_estimates(e: pd.DataFrame) -> dict:
    """Half-spreads in bp from the two-day rows of ar_cs (ok rows only). PRIMARY: AR pooled = sqrt(max(mean s2, 0)) / 2 over the
    segment (unbiased under a zero spread; Abdi-Ranaldo's average-then-root form) and CS monthly = mean over calendar months of
    max(month mean of raw S, 0) / 2. ARMS: AR monthly (root of each month's mean s2, floored at 0, averaged) and the 'clipped
    two-day' forms of both (negatives set to 0 per two-day estimate, then averaged), which carry a volatility floor."""
    e = e[e["ok"]]
    if len(e) == 0:
        return {}
    m = pd.DatetimeIndex(e.index).to_period("M")
    s2m = e["s2_ar"].groupby(m).mean()
    csm = e["S_cs_raw"].groupby(m).mean()
    return {"ar_pooled": float(1e4 * math.sqrt(max(e["s2_ar"].mean(), 0.0)) / 2), "cs_month": float(1e4 * csm.clip(lower=0).mean() / 2),
            "ar_month": float(1e4 * np.sqrt(s2m.clip(lower=0)).mean() / 2), "ar_clip": float(1e4 * e["s_ar"].mean() / 2), "cs_clip": float(1e4 * e["S_cs"].mean() / 2)}


def fc_zero_spread_null(sigma_d: float, rng: np.random.Generator, days: int, reps: int = 5, steps: int = 100) -> dict:
    """Zero-spread worlds: GBM with daily vol sigma_d sampled at `steps` intraday points over `days` business days; each estimator's
    mean and max over `reps` worlds is its floor / noise at that market's volatility and sample size."""
    vals = []
    idx = pd.bdate_range("2005-01-03", periods=days)
    for _ in range(reps):
        z = rng.standard_normal((days, steps)) * sigma_d / math.sqrt(steps)
        lp = np.cumsum(z.ravel()).reshape(days, steps)
        px = pd.DataFrame({"open": np.exp(lp[:, 0]), "high": np.exp(lp.max(1)), "low": np.exp(lp.min(1)), "close": np.exp(lp[:, -1])}, index=idx)
        px["roll"], px["degenerate"], px["inconsistent"] = False, False, False
        vals.append(fc_estimates(ar_cs(px)))
    return {k: {"mean": float(np.mean([v[k] for v in vals])), "max": float(np.max([v[k] for v in vals]))} for k in vals[0]}


def futcost_counts() -> dict:
    M = fc_markets()
    out = {}
    for code, m in M.items():
        px = fc_frame(code, m)
        if px is None:
            out[code] = {"rows": 0}
            continue
        out[code] = {"kept": m["kept"], "rows": int(len(px)), "first": str(px.index.min().date()), "rolls": int(px["roll"].sum()),
                     "degenerate": int(px["degenerate"].sum()), "inconsistent": int(px["inconsistent"].sum()),
                     "rows_per_era": {e: int(len(px.loc[a:b])) for e, a, b in FC_ERAS}}
    return {"markets": out, "n_markets": len(out), "n_kept": int(sum(1 for v in out.values() if v.get("kept")))}


def futcost() -> dict:
    from ai_trader.research.trendsr import run as TR

    _start()
    M = fc_markets()
    fx = TR.fx_dict()
    rng = np.random.default_rng(C.SEED + 70)
    rows = []
    for code, m in M.items():
        px = fc_frame(code, m)
        if px is None:
            continue
        e = ar_cs(px)
        f = fx.get(m["ccy"]).reindex(e.index).ffill().to_numpy() if m["ccy"] != "USD" and m["ccy"] in fx else None
        e["cost_bps"] = model_cost_bps(e["close"].to_numpy(), m, f)
        lr = np.log(px["close"]).diff().reindex(e.index)
        for era, a, b in FC_ERAS:
            g = e.loc[a:b]
            g = g[g["ok"]]
            if len(g) < 100:
                continue
            sig = float(lr.loc[g.index].std())
            est = fc_estimates(g)
            nul = fc_zero_spread_null(sig, rng, days=len(g))
            rows.append({"market": code, "kept": m["kept"], "era": era, "pairs": int(len(g)), **{f"{k}_half_bps": v for k, v in est.items()},
                         "ar_neg_share": float((g["s2_ar"] < 0).mean()), "cs_neg_share": float((g["S_cs_raw"] < 0).mean()),
                         "model_cost_bps": float(np.median(g["cost_bps"])), "tick_bps": float(np.median(1e4 * m["tick"] / g["close"])), "daily_sigma": sig,
                         **{f"null_{k}_mean": v["mean"] for k, v in nul.items()}, **{f"null_{k}_max": v["max"] for k, v in nul.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(C.guard(C.OUT / "futcost_table.csv"), index=False, lineterminator="\n")
    out = {"id": "D-FUTCOST-AR", "proxy": True, "rows": int(len(T)), "eras": {}}
    for sel, G in (("kept", T[T.kept]), ("all", T)):
        o = {}
        for era, *_ in FC_ERAS:
            g = G[G.era == era]
            if g.empty:
                continue
            o[era] = {"markets": int(len(g)), "median_model_cost_bps": float(g["model_cost_bps"].median()), "median_tick_bps": float(g["tick_bps"].median()),
                      "median_daily_sigma": float(g["daily_sigma"].median())}
            for k in ("ar_pooled", "cs_month", "ar_month", "ar_clip", "cs_clip"):
                col = f"{k}_half_bps"
                o[era][k] = {"median_half_bps": float(g[col].median()), "median_ratio_to_model": float((g[col] / g["model_cost_bps"]).median()),
                             "median_null_mean_bps": float(g[f"null_{k}_mean"].median()), "share_above_null_max": float((g[col] > g[f"null_{k}_max"]).mean()),
                             "share_above_model": {f"x{q:g}": float((g[col] > q * g["model_cost_bps"]).mean()) for q in FC_MULTS}}
            o[era]["bracket_bps"] = [float(min(g["ar_pooled_half_bps"].median(), g["cs_month_half_bps"].median(), g["model_cost_bps"].median())),
                                     float(max(g["ar_pooled_half_bps"].median(), g["cs_month_half_bps"].median(), g["model_cost_bps"].median()))]
        out["eras"][sel] = o
    f = pd.read_parquet(C.R / "trendsr" / "daily_futures.parquet")
    from ai_trader.research.ideation13 import v11param as VP

    out["cost_sensitivity_V0_IS_sharpe"] = {k: VP.sharpe(VP.seg(f[k], "IS")) for k in ("V0", "V3_cost1.5", "V4_cost2") if k in f}
    import json

    roll = json.loads((C.R / "ideation13" / "D-FUT-ROLL.json").read_text(encoding="utf-8"))
    out["d_fut_roll"] = {k: roll.get(k) for k in ("rate", "rate_text", "impact")}
    out["result"] = "descriptive"
    C.save("res_futcost.json", out)
    return out


# ================================================================================================ verdicts
def verdicts() -> dict:
    from ai_trader.research import ledger

    c = C.load("res_corr17.json")
    v = C.load("res_volx.json")
    fam = {h: ledger.family_of(C.FAMILY[h]) for h in ("REP-V1CP-CORR17", "AUD-V1CP-VOLX")}
    p = {"REP-V1CP-CORR17": c["decisive_p"], "AUD-V1CP-VOLX": v["decisive_p"]}
    pa = {"REP-V1CP-CORR17": c["decisive_p_analytic"], "AUD-V1CP-VOLX": v["decisive_p_analytic"]}
    hm, ha = C.holm(p), C.holm(pa)
    nt = {f: ledger.n_trials(f) for f in set(fam.values()) | {"PROGRAM"}}
    out = {"ids": {}, "n_trials": nt}
    for h, r in (("REP-V1CP-CORR17", c), ("AUD-V1CP-VOLX", v)):
        out["ids"][h] = {"verdicts": r["verdicts"], "decisive_p": p[h], "decisive_p_analytic": pa[h], "holm_all": hm[h], "holm_all_analytic": ha[h],
                         "ledger_family": fam[h], "sidak": {"family": C.sidak(p[h], nt[fam[h]]), "program": C.sidak(p[h], nt["PROGRAM"])}}
    C.save("verdicts.json", out)
    return out


if __name__ == "__main__":
    fns = {"corr17": corr17, "volx": volx, "ddl": ddl, "ddl_summarise": ddl_summarise, "futcost": futcost, "verdicts": verdicts}
    for a in sys.argv[1:]:
        fns[a]()
