"""FUNDX signal tests: in-house PIT factors, abnormal returns, rank IC / Fama-MacBeth / decile spreads, Holm / BH,
event studies, CPCV model selection with PBO and deflated Sharpe.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_signals run

Registered: research/hypotheses_pending/FUNDX.yaml (H-FUNDX-1..20). Signals are computed on the full history and the
statistics split by segment afterwards (protocol 3b). Segment of a monthly observation = the start of its return window
(first trading day after D): llm_in_sample if it starts before 2026-07-01, clean_holdout otherwise; in-sample h63 windows
must also END before the cutoff (D <= 2026-03-31).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.fundx_data import OUT, RAW

CUT_D = date(2026, 6, 30)          # D >= this -> return window starts on/after 2026-07-01 (clean holdout)
CUT_D63 = date(2026, 3, 31)        # last in-sample D for h63 (window ends before the cutoff)
F1 = ["S1_bm", "S2_ey", "S3_fcfy", "S4_gpa", "S5_roic", "S6_gmstab", "S7_acc", "S8_ag", "S9_refi", "S12_ear", "S13_sue",
      "S14_ins", "S15_si", "S16_ftd"]
F2 = ["S10_moat", "S17_act", "S18_sent", "S19_conf"]
HID = {"S1_bm": "H-FUNDX-1", "S2_ey": "H-FUNDX-2", "S3_fcfy": "H-FUNDX-3", "S4_gpa": "H-FUNDX-4", "S5_roic": "H-FUNDX-5",
       "S6_gmstab": "H-FUNDX-6", "S7_acc": "H-FUNDX-7", "S8_ag": "H-FUNDX-8", "S9_refi": "H-FUNDX-9", "S10_moat": "H-FUNDX-10",
       "S11_dcf": "H-FUNDX-11", "S12_ear": "H-FUNDX-12", "S13_sue": "H-FUNDX-13", "S14_ins": "H-FUNDX-14", "S15_si": "H-FUNDX-15",
       "S16_ftd": "H-FUNDX-16", "S17_act": "H-FUNDX-17", "S18_sent": "H-FUNDX-18", "S19_conf": "H-FUNDX-19"}
FACTORS = ["MKT", "SMB", "HML", "UMD", "RMW", "CMA"]
ROOT_MODELS = OUT.parents[1] / "models" / "fundx"          # data/models/fundx (git-ignored)


# ------------------------------------------------------------------ statistics helpers


def nw_t(x: np.ndarray, lags: int = 3) -> tuple[float, float, int]:
    """Mean, Newey-West (Bartlett) t-stat and n of a time series (NaNs dropped)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return (float(np.mean(x)) if n else float("nan")), float("nan"), n
    m = x.mean()
    e = x - m
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(s, 1e-300) / n)
    return float(m), float(m / se), n


def p_one(t: float, n: int, sign: int = 1) -> float:
    if not np.isfinite(t) or n < 3:
        return float("nan")
    return float(stats.t.sf(sign * t, df=max(n - 1, 1)))


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted((v, k) for k, v in p.items() if np.isfinite(v))
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def bh(p: dict[str, float]) -> dict[str, float]:
    items = sorted((v, k) for k, v in p.items() if np.isfinite(v))
    m, out, run = len(items), {}, 1.0
    for i in range(m - 1, -1, -1):
        v, k = items[i]
        run = min(run, v * m / (i + 1))
        out[k] = run
    return out


def rank_gauss(x: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    n = ok.sum()
    if n < 2:
        return out
    r = stats.rankdata(x[ok])
    out[ok] = stats.norm.ppf((r - 0.5) / n)
    return out


# ------------------------------------------------------------------ data


def rf_monthly() -> dict[date, float]:
    """3-month T-bill (DGS3MO, %) as of each date -> per-period simple rate (annual / 12), PIT by knowledge_date."""
    m = pl.read_parquet(RAW / "macro_obs.parquet").filter(pl.col("series_id") == "fred:DGS3MO").sort("date")
    m = m.group_by("date").agg(pl.col("value").last()).sort("date")
    return dict(zip(m["date"].to_list(), (m["value"] / 100 / 12).to_list(), strict=True))


def drop_mcap_unit_errors(p: pl.DataFrame, verbose: bool = False) -> pl.DataFrame:
    """Correction 2026-12-21: drop panel rows with an implausible PIT market cap (share-count unit errors, e.g. ON 3.6e15,
    AA 4.3e15, BRK-B 1.3e14 USD), with the exact XSEQ rule (xseq_data.MAX_MCAP_DV / MAX_MCAP: mcap / median 21 d dollar
    volume > 2e4 or mcap > 6e12), then recompute the sector-adjusted returns AR_sec within the cleaned eligible
    cross-section (same definition as fundx_panel.build_panel)."""
    from ai_trader.research.xseq_data import MAX_MCAP, MAX_MCAP_DV
    bad = (pl.col("mcap") / pl.col("dv21") > MAX_MCAP_DV) | (pl.col("mcap") > MAX_MCAP)
    if verbose:
        nb = p.filter(bad)
        print(f"mcap filter: dropping {nb.height} of {p.height} rows ({nb['security_id'].n_unique()} securities) with "
              f"mcap / dv21 > {MAX_MCAP_DV:g} or mcap > {MAX_MCAP:g}", flush=True)
    p = p.filter(~bad)
    for h in ("r5", "r21", "r63"):
        if h in p.columns:
            p = p.with_columns((pl.col(h) - pl.col(h).mean().over("D", "sector_id")).alias(f"ar_{h}"))
    return p


def load_panel(clean: bool = True) -> pl.DataFrame:
    """FUNDX panel; clean=True (default since the 2026-12-21 correction) applies drop_mcap_unit_errors. clean=False
    reproduces the 2026-12-19 (contaminated) inputs."""
    p = pl.read_parquet(OUT / "panel.parquet")
    if clean:
        p = drop_mcap_unit_errors(p, verbose=True)
    rf = rf_monthly()
    keys = sorted(rf)
    ks = np.array(keys, dtype="datetime64[D]")
    Ds = p["D"].unique().sort().to_list()
    rfD = {}
    for d in Ds:
        i = np.searchsorted(ks, np.datetime64(d, "D"), side="right") - 1
        rfD[d] = rf[keys[i]] if i >= 0 else 0.0
    p = p.with_columns(pl.col("D").replace_strict(rfD, return_dtype=pl.Float64).alias("rf"))
    by = json.loads((OUT.parent / "dcxt" / "universe.json").read_text(encoding="utf-8"))["symbols"]
    tick = {r["underlying"].replace(".", "-").upper(): s for s, r in by.items() if r["type"] == "stock" and r["region"] == "US"}
    tick.update({r["underlying"].upper(): s for s, r in by.items() if r["type"] == "stock" and r["region"] == "US"})
    p = p.with_columns(pl.col("ticker").str.to_uppercase().replace_strict(tick, default=None).alias("bybit"))
    return p


# ------------------------------------------------------------------ factors and abnormal returns


def build_factors(p: pl.DataFrame) -> pl.DataFrame:
    """Value-weight 2x3 sorts on the eligible universe at each D; returns of period m (r21, log -> simple)."""
    p = p.with_columns((pl.col("ebit") / pl.col("be")).alias("_op"), (-pl.col("S8_ag")).alias("_ag"), pl.col("r21").exp().sub(1).alias("_ret"))
    rows = []
    for (d,), g in p.filter(pl.col("r21").is_not_null()).group_by(["D"], maintain_order=True):
        w = g["mcap"].to_numpy()
        ret = g["_ret"].to_numpy()
        rf = g["rf"][0]
        big = g["mcap"].to_numpy() >= np.median(w)
        out = {"D": d, "MKT": float(np.sum(w * ret) / np.sum(w) - rf), "rf": rf}

        def ls(col: str, hi_good: bool = True) -> float:
            x = g[col].to_numpy().astype(float)
            ok = np.isfinite(x) & (col != "_op" or True)
            if col == "_op":
                ok &= g["be"].to_numpy() > 0
            if ok.sum() < 30:
                return float("nan")
            lo_b, hi_b = np.nanpercentile(x[ok], [30, 70])
            vals = []
            for sz in (big, ~big):
                hi = ok & sz & (x >= hi_b)
                lo = ok & sz & (x <= lo_b)
                if hi.sum() < 3 or lo.sum() < 3:
                    return float("nan")
                vals.append(np.sum(w[hi] * ret[hi]) / np.sum(w[hi]) - np.sum(w[lo] * ret[lo]) / np.sum(w[lo]))
            v = float(np.mean(vals))
            return v if hi_good else -v

        out["HML"] = ls("S1_bm")
        out["UMD"] = ls("mom")
        out["RMW"] = ls("_op")
        out["CMA"] = -ls("_ag")
        # SMB: small minus big, averaged over the B/M terciles
        x = g["S1_bm"].to_numpy().astype(float)
        ok = np.isfinite(x)
        lo_b, hi_b = np.nanpercentile(x[ok], [30, 70])
        smb = []
        for sel in (x <= lo_b, (x > lo_b) & (x < hi_b), x >= hi_b):
            s, b = ok & sel & ~big, ok & sel & big
            smb.append(np.sum(w[s] * ret[s]) / np.sum(w[s]) - np.sum(w[b] * ret[b]) / np.sum(w[b]))
        out["SMB"] = float(np.mean(smb))
        rows.append(out)
    return pl.DataFrame(rows).sort("D")


def add_ar_ff(p: pl.DataFrame, fac: pl.DataFrame, window: int = 36, min_obs: int = 24) -> pl.DataFrame:
    """AR_ff = r - rf - beta' F with beta from the trailing `window` periods (strictly before m)."""
    fac = fac.with_row_index("m_f")
    Dlist = fac["D"].to_list()
    F = fac.select(FACTORS).to_numpy()
    rf = fac["rf"].to_numpy()
    mpos = {d: i for i, d in enumerate(Dlist)}
    q = p.select("security_id", "D", "r21").filter(pl.col("D").is_in(Dlist))
    q = q.with_columns(pl.col("D").replace_strict(mpos, return_dtype=pl.Int32).alias("mi"), (pl.col("r21").exp() - 1).alias("ret"))
    out_s, out_d, out_ar = [], [], []
    for (sid,), g in q.group_by(["security_id"]):
        mi = g["mi"].to_numpy()
        order = np.argsort(mi)
        mi = mi[order]
        ret = g["ret"].to_numpy()[order]
        ex = ret - rf[mi]
        for j in range(len(mi)):
            m = mi[j]
            sel = (mi < m) & (mi >= m - window) & np.isfinite(ex)
            if sel.sum() < min_obs or not np.isfinite(ex[j]):
                continue
            X = np.c_[np.ones(sel.sum()), F[mi[sel]]]
            if not np.all(np.isfinite(X)):
                ok = np.all(np.isfinite(X), axis=1)
                if ok.sum() < min_obs:
                    continue
                X, y = X[ok], ex[sel][ok]
            else:
                y = ex[sel]
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            if not np.all(np.isfinite(F[m])):
                continue
            out_s.append(sid)
            out_d.append(Dlist[m])
            out_ar.append(float(ex[j] - F[m] @ b[1:]))
    ar = pl.DataFrame({"security_id": out_s, "D": out_d, "arff_r21": out_ar})
    p = p.join(ar, on=["security_id", "D"], how="left")
    p = p.sort("security_id", "D").with_columns(
        (pl.col("arff_r21") + pl.col("arff_r21").shift(-1).over("security_id") + pl.col("arff_r21").shift(-2).over("security_id")).alias("arff_r63"))
    # keep h63 only when the three periods are consecutive month-ends
    p = p.with_columns((pl.col("m").shift(-2).over("security_id") - pl.col("m")).alias("_gap"))
    return p.with_columns(pl.when(pl.col("_gap") == 2).then(pl.col("arff_r63")).alias("arff_r63")).drop("_gap")


# ------------------------------------------------------------------ cross-sectional tests


def monthly_stats(p: pl.DataFrame, sig: str, y: str, min_n: int = 30) -> pl.DataFrame:
    """Per D: Spearman IC, FM slope on rank-gauss signal (with rank-gauss log size), D10 - D1 EW spread, n."""
    rows = []
    for (d,), g in p.select("D", sig, y, "lnmcap").drop_nulls([sig, y]).group_by(["D"], maintain_order=True):
        x = g[sig].to_numpy().astype(float)
        yy = g[y].to_numpy().astype(float)
        ok = np.isfinite(x) & np.isfinite(yy)
        if ok.sum() < min_n or np.nanstd(x[ok]) == 0:
            continue
        x, yy, sz = x[ok], yy[ok], g["lnmcap"].to_numpy()[ok]
        ic = stats.spearmanr(x, yy).statistic
        z = rank_gauss(x)
        zs = rank_gauss(sz)
        X = np.c_[np.ones(len(z)), z, zs]
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        uq = np.unique(x)
        if len(uq) >= 10:
            dec = np.ceil(stats.rankdata(x) / len(x) * 10).clip(1, 10)
            spread = yy[dec == 10].mean() - yy[dec == 1].mean()
        elif len(uq) == 2:                                   # binary signal (13D flag)
            spread = yy[x == uq[1]].mean() - yy[x == uq[0]].mean()
        else:
            spread = float("nan")
        rows.append({"D": d, "ic": float(ic), "fm": float(b[1]), "spread": float(spread), "n": int(ok.sum())})
    return pl.DataFrame(rows, schema={"D": pl.Date, "ic": pl.Float64, "fm": pl.Float64, "spread": pl.Float64, "n": pl.Int64})


def seg_summary(ms: pl.DataFrame, lags: int, cut: date, holdout_from: date = CUT_D) -> dict:
    out = {}
    for seg, sub in (("llm_in_sample", ms.filter(pl.col("D") <= cut)), ("clean_holdout", ms.filter(pl.col("D") >= holdout_from))):
        r = {"months": sub.height}
        for c in ("ic", "fm", "spread"):
            m, t, n = nw_t(sub[c].to_numpy(), lags)
            r[c] = m
            r[f"t_{c}"] = t
        r["p_ic"] = p_one(r["t_ic"], sub.height)
        r["p_spread"] = p_one(r["t_spread"], sub.height)
        sp = sub["spread"].drop_nans().drop_nulls().to_numpy()
        r["sharpe_spread_ann"] = float(sp.mean() / sp.std(ddof=1) * math.sqrt(12)) if len(sp) > 2 and sp.std() > 0 else float("nan")
        r["mean_n"] = float(sub["n"].mean()) if sub.height else 0.0
        out[seg] = r
    return out


def event_studies(p: pl.DataFrame) -> dict:
    out = {}
    ev = pl.read_parquet(OUT / "events_earnings.parquet").filter(pl.col("ear").is_finite())
    secs = pl.read_parquet(RAW / "secs.parquet").select("security_id", "sector_id")
    # restrict to securities that were ever eligible (liquid, >= 300 M)
    elig = p.select("security_id").unique()
    ev = ev.join(elig, on="security_id").join(secs, on="security_id", how="left")
    ev = ev.with_columns(pl.col("reaction_date").dt.truncate("1mo").alias("mo"))
    ev = ev.with_columns(pl.col("ear").rank().over("mo").alias("_r"), pl.len().over("mo").alias("_n"))
    ev = ev.with_columns((pl.col("_r") / pl.col("_n") * 3).ceil().clip(1, 3).alias("terc"))
    for seg, sub in (("llm_in_sample", ev.filter(pl.col("reaction_date") < date(2026, 7, 1))), ("clean_holdout", ev.filter(pl.col("reaction_date") >= date(2026, 7, 1)))):
        r = {"events": sub.height}
        for h in ("car_2_21", "car_2_63"):
            s = sub.filter(pl.col(h).is_finite())
            g = s.group_by("mo").agg((pl.col(h).filter(pl.col("terc") == 3).mean() - pl.col(h).filter(pl.col("terc") == 1).mean()).alias("d")).sort("mo")
            m, t, n = nw_t(g["d"].to_numpy(), 3 if h == "car_2_63" else 1)
            r[h] = {"top_minus_bottom": m, "t": t, "months": n, "events": s.height}
        out[seg] = r
    out_e = {"earnings_ear_tercile": out}
    act = pl.read_parquet(OUT / "events_activist.parquet").filter(pl.col("px_before") >= 5)
    act = act.join(elig, on="security_id", how="inner")
    act = act.with_columns(pl.col("filed_date").dt.truncate("1mo").alias("mo"))
    res = {}
    for seg, sub in (("llm_in_sample", act.filter(pl.col("filed_date") < date(2026, 7, 1))), ("clean_holdout", act.filter(pl.col("filed_date") >= date(2026, 7, 1)))):
        r = {"events": sub.height}
        for h in ("car_0_1", "car_2_63"):
            g = sub.filter(pl.col(h).is_finite()).group_by("mo").agg(pl.col(h).mean()).sort("mo")
            m, t, n = nw_t(g[h].to_numpy(), 1 if h == "car_0_1" else 3)
            r[h] = {"mean": m, "t": t, "months": n, "events": int(sub.filter(pl.col(h).is_finite()).height),
                    "median_event": float(sub[h].drop_nans().median()) if sub.height else float("nan")}
        res[seg] = r
    out_e["activist_13d"] = res
    return out_e


# ------------------------------------------------------------------ CPCV / PBO / DSR


def cpcv_splits(months: list[date], n_groups: int = 8, k: int = 2, purge: int = 3, embargo: int = 1):
    from itertools import combinations
    n = len(months)
    edges = np.linspace(0, n, n_groups + 1).astype(int)
    groups = [list(range(edges[i], edges[i + 1])) for i in range(n_groups)]
    for comb in combinations(range(n_groups), k):
        test = sorted(i for g in comb for i in groups[g])
        ban = set()
        for g in comb:
            lo, hi = groups[g][0], groups[g][-1]
            ban.update(range(max(0, lo - purge), lo))
            ban.update(range(hi + 1, min(n, hi + 1 + purge + embargo)))
        train = [i for i in range(n) if i not in ban and i not in set(test)]
        yield comb, train, test


def model_selection(p: pl.DataFrame, sigs: list[str]) -> dict:
    """CPCV on the in-sample months: single signals, EW composite, ridge, GBR(d3), MLP(16); OOS rank IC per month."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor

    d = p.filter(pl.col("D") < CUT_D).filter(pl.col("ar_r21").is_not_null())
    d = d.filter(pl.col("D") >= date(2012, 6, 1))
    months = d["D"].unique().sort().to_list()
    Z = {}
    for (dd,), g in d.group_by(["D"], maintain_order=True):
        cols = []
        for s in sigs:
            z = rank_gauss(g[s].to_numpy().astype(float))
            cols.append(np.nan_to_num(z, nan=0.0))            # missing -> neutral
        Z[dd] = (np.column_stack(cols), g["ar_r21"].to_numpy().astype(float))
    configs = {f"single:{s}": None for s in sigs} | {"ew_composite": None, "ridge": None, "gbr_d3": None, "mlp16": None}
    ic = {c: {m: [] for m in months} for c in configs}
    paths = []
    rng = np.random.default_rng(7)
    for comb, train, test in cpcv_splits(months):
        tr = [months[i] for i in train]
        te = [months[i] for i in test]
        Xtr = np.vstack([Z[m][0] for m in tr])
        ytr = np.concatenate([Z[m][1] for m in tr])
        ytr = np.clip(ytr, np.nanpercentile(ytr, 1), np.nanpercentile(ytr, 99))
        sub = rng.choice(len(ytr), size=min(len(ytr), 120_000), replace=False)
        models = {"ridge": Ridge(alpha=10.0).fit(Xtr, ytr)}
        models["gbr_d3"] = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=200).fit(Xtr[sub], ytr[sub])
        models["mlp16"] = MLPRegressor(hidden_layer_sizes=(16,), alpha=1e-3, max_iter=60, early_stopping=True, random_state=7).fit(Xtr[sub], ytr[sub] * 10)
        # IS sign of each single signal (train months) for the EW composite
        sign = np.sign([np.nanmean([stats.spearmanr(Z[m][0][:, j], Z[m][1]).statistic for m in tr[::3]]) for j in range(len(sigs))])
        path = {"test_groups": comb}
        for m in te:
            X, y = Z[m]
            preds = {f"single:{s}": X[:, j] for j, s in enumerate(sigs)}
            preds["ew_composite"] = X @ sign
            for k_, mdl in models.items():
                preds[k_] = mdl.predict(X)
            for c, pr in preds.items():
                v = stats.spearmanr(pr, y).statistic if np.std(pr) > 0 else np.nan
                ic[c][m].append(v)                       # each month is tested in 7 CPCV splits: averaged below
                path.setdefault(c, []).append(v)
        paths.append(path)
    ic = {c: {m: float(np.nanmean(v)) if v else np.nan for m, v in ic[c].items()} for c in configs}
    pl.DataFrame({"D": months} | {c: [ic[c][m] for m in months] for c in configs}).write_parquet(OUT / "cpcv_ic.parquet")
    summ = {}
    for c in configs:
        v = np.array([ic[c][m] for m in months])
        mm, t, n = nw_t(v, 3)
        per_split = [np.nanmean(pp[c]) for pp in paths]
        summ[c] = {"mean_ic": mm, "t": t, "months": n, "split_ic_median": float(np.nanmedian(per_split)),
                   "split_ic_min": float(np.nanmin(per_split)), "split_ic_p25": float(np.nanpercentile(per_split, 25))}
    # PBO via CSCV over monthly OOS IC series (16 blocks)
    mat = np.array([[ic[c][m] for m in months] for c in configs])
    summ["_pbo"] = pbo_cscv(mat, list(configs), n_blocks=16)
    # beats-ridge count across splits for nonlinear challengers
    for c in ("gbr_d3", "mlp16"):
        wins = sum(np.nanmean(pp[c]) >= np.nanmean(pp["ridge"]) + 0.005 for pp in paths)
        summ[c]["splits_beating_ridge_by_0.005"] = int(wins)
        summ[c]["splits"] = len(paths)
    return summ


def pbo_cscv(mat: np.ndarray, names: list[str], n_blocks: int = 16) -> dict:
    """Probability of backtest overfitting (Bailey et al. 2017) on a (configs x months) performance matrix."""
    from itertools import combinations
    n = mat.shape[1]
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    blocks = [np.arange(edges[i], edges[i + 1]) for i in range(n_blocks)]
    logits = []
    for comb in combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[i] for i in comb])
        oos_idx = np.concatenate([blocks[i] for i in range(n_blocks) if i not in comb])
        perf_is = np.nanmean(mat[:, is_idx], axis=1) / (np.nanstd(mat[:, is_idx], axis=1) + 1e-12)
        perf_oos = np.nanmean(mat[:, oos_idx], axis=1) / (np.nanstd(mat[:, oos_idx], axis=1) + 1e-12)
        best = int(np.nanargmax(perf_is))
        rank = stats.rankdata(perf_oos)[best] / (len(names) + 1)
        logits.append(math.log(rank / (1 - rank)))
    logits = np.array(logits)
    return {"pbo": float(np.mean(logits <= 0)), "n_combinations": len(logits), "median_logit": float(np.median(logits))}


def deflated_sharpe(sr_ann: float, n_obs: int, n_trials: int, skew: float = 0.0, kurt: float = 3.0, sr_var_ann: float | None = None) -> float:
    """Bailey-Lopez de Prado DSR on monthly observations; sr inputs annualised."""
    sr = sr_ann / math.sqrt(12)
    v = (sr_var_ann / 12) if sr_var_ann else (1.0 / n_obs)
    e = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - e) * stats.norm.ppf(1 - 1 / n_trials) + e * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z))


# ------------------------------------------------------------------ driver


def run() -> dict:
    p = load_panel()
    fac = build_factors(p)
    fac.write_parquet(OUT / "factors_inhouse.parquet")
    p = add_ar_ff(p, fac)
    p.write_parquet(OUT / "panel_ar.parquet")
    res: dict = {"factors": {}, "signals": {}, "by_subset": {}}
    for f_ in FACTORS:
        x = fac.filter(pl.col("D") < CUT_D)[f_].to_numpy()
        m, t, n = nw_t(x, 3)
        res["factors"][f_] = {"mean_monthly": m, "t": t, "months": n}
    allsig = F1 + F2 + ["S11_dcf"]
    monthly = {}
    for s in allsig:
        r = {}
        for y, lags, cut in (("ar_r21", 3, CUT_D - timedelta(days=1)), ("arff_r21", 3, CUT_D - timedelta(days=1)),
                             ("ar_r63", 3, CUT_D63), ("ar_r5", 1, CUT_D - timedelta(days=1))):
            ms = monthly_stats(p, s, y, min_n=10 if s in ("S19_conf", "S11_dcf") else 30)
            r[y] = seg_summary(ms, lags, cut)
            if y == "ar_r21":
                monthly[s] = ms
        pby = p.filter(pl.col("bybit").is_not_null())
        msb = monthly_stats(pby, s, "ar_r21", min_n=10)
        r["bybit_ar_r21"] = seg_summary(msb, 3, CUT_D - timedelta(days=1))
        res["signals"][s] = r
        print(f"{s}: IS IC {r['ar_r21']['llm_in_sample']['ic']:+.4f} t {r['ar_r21']['llm_in_sample']['t_ic']:+.2f} "
              f"m {r['ar_r21']['llm_in_sample']['months']}", flush=True)
    pl.concat([ms.with_columns(pl.lit(s).alias("signal")) for s, ms in monthly.items()]).write_parquet(OUT / "ic_monthly.parquet")
    p1 = {s: res["signals"][s]["ar_r21"]["llm_in_sample"]["p_ic"] for s in F1}
    p2 = {s: res["signals"][s]["ar_r21"]["llm_in_sample"]["p_ic"] for s in F2}
    res["holm_F1"], res["bh_F1"], res["holm_F2"] = holm(p1), bh(p1), holm(p2)
    # REFI x rate-up interaction (registered with H-FUNDX-9)
    cyc = pl.read_parquet(RAW / "cb_rates.parquet").select("date", "policy_rate").sort("date")
    ms9 = monthly["S9_refi"].sort("D")
    dts = np.array(cyc["date"].to_list(), dtype="datetime64[D]")
    pr = cyc["policy_rate"].to_numpy()

    def rate_at(d):
        i = np.searchsorted(dts, np.datetime64(d, "D"), side="right") - 1
        return pr[i] if i >= 0 else np.nan
    up = np.array([rate_at(d) - rate_at(date(d.year - 2, d.month, min(d.day, 28))) >= 1.0 for d in ms9["D"].to_list()])
    ins = np.array([d < CUT_D for d in ms9["D"].to_list()])
    icv = ms9["ic"].to_numpy()
    diff = np.where(up, icv, np.nan)
    m_up, t_up, n_up = nw_t(icv[up & ins], 3)
    m_dn, t_dn, n_dn = nw_t(icv[~up & ins], 3)
    xx = np.c_[np.ones(ins.sum()), up[ins].astype(float)]
    b, *_ = np.linalg.lstsq(xx, icv[ins], rcond=None)
    e = icv[ins] - xx @ b
    import statsmodels.api as sm
    fit = sm.OLS(icv[ins], xx).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    res["refi_interaction"] = {"ic_rate_up": m_up, "months_up": n_up, "ic_other": m_dn, "months_other": n_dn,
                               "diff": float(fit.params[1]), "t_diff": float(fit.tvalues[1])}
    del diff, e
    res["events"] = event_studies(p)
    sel = model_selection(p, F1)
    res["cpcv"] = sel
    pl.DataFrame({"D": fac["D"]}).write_parquet(OUT / "months.parquet")
    (OUT / "signals.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["run"]
    if a[0] == "run":
        run()
    elif a[0] == "freeze":
        print(json.dumps(freeze_gbr(), indent=1))
    elif a[0] == "freeze-ridge":
        print(json.dumps({k: v for k, v in freeze_ridge().items() if k != "coef"}, indent=1, default=str))
    elif a[0] == "holdout-models":
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "ic_by_month"} if isinstance(v, dict) else v for k, v in holdout_models().items()}, indent=1, default=float))
    return 0



def holdout_models() -> dict:
    """Fit ridge / GBR(d3) / MLP on all in-sample months (labels end before the cutoff), score the holdout months once."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor

    p = pl.read_parquet(OUT / "panel_ar.parquet")
    res = json.loads((OUT / "signals.json").read_text(encoding="utf-8"))

    def mats(sub: pl.DataFrame):
        out = []
        for (dd,), g in sub.group_by(["D"], maintain_order=True):
            X = np.column_stack([np.nan_to_num(rank_gauss(g[s].to_numpy().astype(float)), nan=0.0) for s in F1])
            out.append((dd, X, g["ar_r21"].to_numpy().astype(float), g["bybit"].is_not_null().to_numpy()))
        return out
    tr = mats(p.filter((pl.col("D") < CUT_D) & (pl.col("D") >= date(2012, 6, 1)) & pl.col("ar_r21").is_not_null()).sort("D"))
    te = mats(p.filter((pl.col("D") >= CUT_D) & pl.col("ar_r21").is_not_null()).sort("D"))
    Xtr = np.vstack([t[1] for t in tr])
    ytr = np.concatenate([t[2] for t in tr])
    ytr = np.clip(ytr, np.nanpercentile(ytr, 1), np.nanpercentile(ytr, 99))
    rng = np.random.default_rng(7)
    sub = rng.choice(len(ytr), size=min(len(ytr), 120_000), replace=False)
    models = {"ridge": Ridge(alpha=10.0).fit(Xtr, ytr),
              "gbr_d3": HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=200).fit(Xtr[sub], ytr[sub]),
              "mlp16": MLPRegressor(hidden_layer_sizes=(16,), alpha=1e-3, max_iter=60, early_stopping=True, random_state=7).fit(Xtr[sub], ytr[sub] * 10)}
    out = {}
    for k, mdl in models.items():
        ics, spreads, ics_by = [], [], []
        for dd, X, y, by in te:
            pr = mdl.predict(X)
            ics.append(stats.spearmanr(pr, y).statistic)
            dec = np.ceil(stats.rankdata(pr) / len(pr) * 10).clip(1, 10)
            spreads.append(y[dec == 10].mean() - y[dec == 1].mean())
            if by.sum() >= 10:
                ics_by.append(stats.spearmanr(pr[by], y[by]).statistic)
        m, t, n = nw_t(np.array(ics), 1)
        ms, ts, _ = nw_t(np.array(spreads), 1)
        mb, tb, nb = nw_t(np.array(ics_by), 1)
        out[k] = {"ic": m, "t_ic": t, "months": n, "p_ic": float(stats.t.sf(t, df=max(n - 1, 1))) if np.isfinite(t) else float("nan"),
                  "d10_d1": ms, "t_d10_d1": ts, "ic_bybit": mb, "t_ic_bybit": tb, "months_bybit": nb, "ic_by_month": [float(x) for x in ics]}
    sel = out["gbr_d3"]
    if sel["months"] < 3:
        verdict, note = "inconclusive", "fewer than 3 holdout months"
    elif sel["ic"] <= 0:
        verdict, note = "contradicts", "selected model (GBR) holdout IC <= 0"
    else:
        verdict, note = "inconclusive", f"selected model (GBR) holdout IC > 0, p {sel['p_ic']:.2f}; in-sample verdict contradicts (composite not best, nonlinear adopted)"
    out["verdict"], out["note"] = verdict, note
    # feature importance proxy for the GBR (permutation on the training subsample, IC drop)
    imp = {}
    base = stats.spearmanr(models["gbr_d3"].predict(Xtr[sub[:40000]]), ytr[sub[:40000]]).statistic
    for j, s in enumerate(F1):
        Xp = Xtr[sub[:40000]].copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        imp[s] = float(base - stats.spearmanr(models["gbr_d3"].predict(Xp), ytr[sub[:40000]]).statistic)
    out["gbr_perm_importance_train"] = imp
    res["holdout_models"] = out
    (OUT / "signals.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return out


def freeze_gbr() -> dict:
    """Freeze the H-FUNDX-F3 model: GBR(d3) on all in-sample months (D <= 2026-05-29), deterministic seed; saved once."""
    import hashlib
    import pickle

    from sklearn.ensemble import HistGradientBoostingRegressor
    path = ROOT_MODELS / "gbr_d3_F3.pkl"
    if path.exists():
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "existing": True}
    p = pl.read_parquet(OUT / "panel_ar.parquet").filter((pl.col("D") < CUT_D) & (pl.col("D") >= date(2012, 6, 1)) & pl.col("ar_r21").is_not_null())
    Xs, ys = [], []
    for (_,), g in p.sort("D").group_by(["D"], maintain_order=True):
        Xs.append(np.column_stack([np.nan_to_num(rank_gauss(g[s].to_numpy().astype(float)), nan=0.0) for s in F1]))
        ys.append(g["ar_r21"].to_numpy().astype(float))
    X, y = np.vstack(Xs), np.concatenate(ys)
    y = np.clip(y, np.nanpercentile(y, 1), np.nanpercentile(y, 99))
    sub = np.random.default_rng(7).choice(len(y), size=min(len(y), 120_000), replace=False)
    m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=200, random_state=7).fit(X[sub], y[sub])
    ROOT_MODELS.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"model": m, "features": F1, "transform": "rank_gauss per month, NaN -> 0", "trained_through_D": "2026-05-29"}))
    meta = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "features": F1}
    (ROOT_MODELS / "gbr_d3_F3.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ------------------------------------------------------------------ H-FUNDX-F3 paired ridge baseline (frozen 2026-12-27)

# The frozen GBR (2026-12-19 20:42) was fit on the 2026-12-19 panel, before the 2026-12-21 mcap correction ("the frozen F3
# model is not refit"); that file was kept byte-for-byte in pre_mcapfix_2026-12-19/. Its sha256 is pinned here.
F3_TRAIN_PANEL = OUT / "pre_mcapfix_2026-12-19" / "panel_ar.parquet"
F3_TRAIN_PANEL_SHA256 = "fe978e06e3de9c09d0a553d8f4ceb235cd9b061191a766f71c5a24b05ce9ddee"
F3_TRAIN_D0 = date(2012, 6, 1)
F3_GBR_SUB, F3_GBR_SEED = 120_000, 7


def _sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def f3_training_set(panel_path) -> dict:
    """The H-FUNDX-F3 training set exactly as freeze_gbr / holdout_models build it: month-ends 2012-06-01 <= D < CUT_D with
    a realised AR_sec h21; the 14 F1 signals rank-gauss per month over those rows, NaN -> 0; target AR_sec h21 clipped at
    its pooled 1st / 99th percentiles. `sub` is the seeded (rng 7) 120,000-row subsample the frozen GBR was fit on.
    Row-set hashes are taken in (D, security_id) order, so they do not depend on the within-month row order."""
    p = pl.read_parquet(panel_path).filter((pl.col("D") < CUT_D) & (pl.col("D") >= F3_TRAIN_D0) & pl.col("ar_r21").is_not_null())
    Xs, ys, ks = [], [], []
    for (_,), g in p.sort("D").group_by(["D"], maintain_order=True):
        Xs.append(np.column_stack([np.nan_to_num(rank_gauss(g[s].to_numpy().astype(float)), nan=0.0) for s in F1]))
        ys.append(g["ar_r21"].to_numpy().astype(float))
        ks.append(g.select(pl.col("D").cast(pl.Utf8), pl.col("security_id").cast(pl.Utf8)))
    X, y_raw = np.vstack(Xs), np.concatenate(ys)
    lo, hi = float(np.nanpercentile(y_raw, 1)), float(np.nanpercentile(y_raw, 99))
    y = np.clip(y_raw, lo, hi)
    sub = np.random.default_rng(F3_GBR_SEED).choice(len(y), size=min(len(y), F3_GBR_SUB), replace=False)
    k = pl.concat(ks)
    d, s = k["D"].to_numpy(), k["security_id"].to_numpy()
    order = np.lexsort((s, d))
    if len(set(zip(d, s, strict=True))) != len(d):
        raise ValueError("duplicate (D, security_id) training rows")
    lines = "\n".join(f"{d[i]}|{s[i]}" for i in order).encode()
    sub_lines = "\n".join(f"{d[i]}|{s[i]}" for i in np.sort(sub)).encode()
    return {"X": X, "y": y, "sub": sub, "clip": (lo, hi), "D_first": str(d.min()), "D_last": str(d.max()),
            "n_months": int(len(np.unique(d))), "rows_sha256": _sha(lines), "sub_rows_sha256": _sha(sub_lines),
            "X_sha256": _sha(np.ascontiguousarray(X[order]).tobytes()), "y_sha256": _sha(np.ascontiguousarray(y[order]).tobytes())}


def freeze_ridge(panel_path=None, out_dir=None, panel_sha256: str | None = F3_TRAIN_PANEL_SHA256,
                 gbr_path=None, check_gbr: bool = True) -> dict:
    """Freeze the H-FUNDX-F3 paired ridge baseline (desk decision 2026-12-27, FUNDX-FEED item 3): Ridge(alpha=10), the
    registered holdout_models configuration, refit on ALL rows of the frozen GBR's training pool (f3_training_set; the
    GBR itself was fit on a seeded 120k subsample of that pool). Refuses (returns the existing manifest) if the artefact
    exists; refuses if the panel sha256 differs from the pinned one or if refitting the GBR on the pool's subsample does
    not reproduce the frozen GBR's predictions exactly (training rows not proven). Reads in-sample rows only
    (D <= 2026-05-29); no holdout or forward outcome is read. Writes ridge_a10_F3.pkl and ridge_a10_F3.json (manifest)."""
    import pickle
    import platform
    import subprocess

    import scipy
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    panel_path = F3_TRAIN_PANEL if panel_path is None else panel_path
    out_dir = ROOT_MODELS if out_dir is None else out_dir
    gbr_path = (ROOT_MODELS / "gbr_d3_F3.pkl") if gbr_path is None else gbr_path
    path, mpath = out_dir / "ridge_a10_F3.pkl", out_dir / "ridge_a10_F3.json"
    if path.exists() or mpath.exists():
        return {**json.loads(mpath.read_text(encoding="utf-8")), "existing": True}
    psha = _sha(panel_path.read_bytes())
    if panel_sha256 is not None and psha != panel_sha256:
        raise ValueError(f"training panel sha256 {psha} != pinned {panel_sha256}")
    T = f3_training_set(panel_path)
    X, y, sub = T["X"], T["y"], T["sub"]
    if T["D_last"] > "2026-05-29":
        raise ValueError(f"training rows reach {T['D_last']} (> 2026-05-29)")
    gbr_check = None
    if check_gbr:
        gbytes = gbr_path.read_bytes()
        frozen = pickle.loads(gbytes)["model"]
        refit = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=200,
                                              random_state=7).fit(X[sub], y[sub])
        diff = float(np.max(np.abs(frozen.predict(X) - refit.predict(X))))
        if diff > 1e-12:
            raise ValueError(f"the pool does not reproduce the frozen GBR (max |pred diff| {diff:g}); training rows not proven")
        gbr_check = {"gbr_sha256": _sha(gbytes), "max_abs_pred_diff": diff, "n_iter": int(refit.n_iter_)}
    r = Ridge(alpha=10.0).fit(X, y)
    rs = Ridge(alpha=10.0).fit(X[sub], y[sub])
    obj = {"model": r, "features": F1, "transform": "rank_gauss per month, NaN -> 0", "trained_through_D": "2026-05-29",
           "target": "AR_sec h21, clipped at the pooled 1st / 99th percentiles", "role": "H-FUNDX-F3 paired ridge baseline (reported)"}
    blob = pickle.dumps(obj)
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, cwd=OUT.parents[2]).stdout.strip() or None
    except Exception:  # noqa: BLE001 - provenance only
        head = None
    rel = path.relative_to(OUT.parents[2]).as_posix() if path.is_relative_to(OUT.parents[2]) else str(path)
    meta = {"path": rel, "sha256": _sha(blob), "hypothesis": "H-FUNDX-F3", "role": obj["role"],
            "model": "sklearn.linear_model.Ridge", "params": r.get_params(),
            "features": F1, "transform": obj["transform"], "target": obj["target"],
            "coef": [float(c) for c in r.coef_], "intercept": float(r.intercept_),
            "training": {"panel": panel_path.relative_to(OUT.parents[2]).as_posix() if panel_path.is_relative_to(OUT.parents[2]) else str(panel_path),
                         "panel_sha256": psha, "filter": "2012-06-01 <= D < 2026-06-30, ar_r21 not null",
                         "n_rows": int(len(y)), "n_months": T["n_months"], "D_first": T["D_first"], "D_last": T["D_last"],
                         "rows_sha256": T["rows_sha256"], "X_sha256": T["X_sha256"], "y_sha256": T["y_sha256"],
                         "clip": list(T["clip"]), "rows": "all rows of the frozen GBR's training pool (the registered holdout_models ridge)"},
            "gbr_subsample": {"n": int(len(sub)), "seed": F3_GBR_SEED, "rows_sha256": T["sub_rows_sha256"],
                              "ridge_on_subsample_coef": [float(c) for c in rs.coef_],
                              "corr_pred_full_vs_subsample": float(np.corrcoef(r.predict(X), rs.predict(X))[0, 1])},
            "gbr_check": gbr_check,
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                         "scipy": scipy.__version__, "polars": pl.__version__, "pickle_protocol": pickle.DEFAULT_PROTOCOL},
            "git_head": head, "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "forward_outcomes_read": False}
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    if _sha(path.read_bytes()) != meta["sha256"]:
        raise OSError("written ridge artefact does not match its sha256")
    mpath.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    raise SystemExit(main())
