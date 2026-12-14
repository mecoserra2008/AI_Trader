"""VOLTF evaluation: stage-1 scores, gate tests, spec A/B, long-gamma proxy, DVOL diagnostic, CPCV / PBO / DSR / SPA,
anchored walk-forward, the robustness meta-filter and parameter stability (block VOLTF, H-VOLTF-1..23).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_eval evaluate     -> data/research/voltf/eval.json
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_eval record       -> research/hypotheses_results.jsonl

Everything reads the stage-1 origin files (voltf_vol) and the Rust aggregates (voltf_rules). Segments: decision / entry
time vs research.knowledge_cutoff. Trade means are clustered by entry day (stationary day bootstrap, block E); day
series use Newey-West (lag 7) or the same bootstrap.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from itertools import combinations

import numpy as np
import polars as pl
from scipy.stats import norm, spearmanr

from ai_trader.research import voltf_data as V
from ai_trader.research import voltf_rules as R

EVAL = V.OUT / "eval.json"
N_BOOT = 2000
SEED = 20261213
CUT_MS = int(V.CUTOFF.timestamp() * 1000)
DAY_MS = 86_400_000
L_HS = ("30m", "1h", "4h", "24h")
FREQS = ("5m", "15m", "1h", "4h")
EPS = 1e-14


# ====================================================================== generic statistics
def nw_t(x: np.ndarray, lag: int = 7) -> tuple[float, float, int]:
    """Mean, Newey-West t and n of a daily series."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan"), float("nan"), n
    m = x.mean()
    e = x - m
    s = e @ e / n
    for L_ in range(1, lag + 1):
        s += 2 * (1 - L_ / (lag + 1)) * (e[L_:] @ e[:-L_]) / n
    se = math.sqrt(max(s, 1e-300) / n)
    return float(m), float(m / se), n


def p_less(t: float) -> float:
    return float(norm.cdf(t)) if np.isfinite(t) else float("nan")


def p_greater(t: float) -> float:
    return float(1 - norm.cdf(t)) if np.isfinite(t) else float("nan")


def holm(ps: list[float]) -> list[float]:
    ps_ = np.array([p if np.isfinite(p) else 1.0 for p in ps])
    o = np.argsort(ps_)
    m = len(ps_)
    adj = np.zeros(m)
    prev = 0.0
    for j, k in enumerate(o):
        prev = max(prev, min(1.0, (m - j) * ps_[k]))
        adj[k] = prev
    return adj.tolist()


def boot_idx(n: int, block: float, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    from ai_trader.research.stress import stationary_boot_idx

    return stationary_boot_idx(n, n_boot, max(block, 1.0), np.random.default_rng(seed))


def sharpe(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd) if sd > 0 else float("nan")


def seg_of_ms(ms: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(ms) >= CUT_MS, "clean_holdout", "llm_in_sample")


def day_of(ms: np.ndarray) -> np.ndarray:
    return (np.asarray(ms, dtype=np.int64) // DAY_MS).astype(np.int64)


# ====================================================================== stage 1
def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        q = rv / f
        return q - np.log(q) - 1


def dm(loss_a: np.ndarray, loss_b: np.ndarray, day: np.ndarray) -> dict:
    """Diebold-Mariano on date-averaged differentials a - b (negative = a better); one-sided p for a < b."""
    d = loss_a - loss_b
    ok = np.isfinite(d)
    if ok.sum() < 50:
        return {"n": int(ok.sum())}
    dd = pl.DataFrame({"d": day[ok], "x": d[ok]}).group_by("d").agg(pl.col("x").mean()).sort("d")["x"].to_numpy()
    m, t, n = nw_t(dd)
    return {"diff": m, "t": t, "p_less": p_less(t), "n_days": n, "n_obs": int(ok.sum()),
            "loss_a": float(np.nanmean(loss_a[ok])), "loss_b": float(np.nanmean(loss_b[ok])), "rel": float(m / np.nanmean(loss_b[ok]))}


def mz(y: np.ndarray, f: np.ndarray, day: np.ndarray) -> dict:
    from ai_trader.research.trend_spec import dk_ols

    ok = np.isfinite(y) & np.isfinite(f)
    if ok.sum() < 50:
        return {}
    r = dk_ols(np.column_stack([np.ones(ok.sum()), f[ok]]), y[ok], day[ok], lag=7)
    return {"a": r["b"][0], "b": r["b"][1], "t_b_minus_1": (r["b"][1] - 1) / r["se"][1], "n": r["n"]}


def base_rate(ms: np.ndarray, end_ms: np.ndarray, up: np.ndarray) -> np.ndarray:
    """P0 at each origin: mean UP over rows whose label ended at or before the origin time (pooled class)."""
    ok = np.isfinite(up)
    o = np.argsort(end_ms[ok])
    e_sorted = end_ms[ok][o]
    cs = np.concatenate([[0.0], np.cumsum(up[ok][o])])
    k = np.searchsorted(e_sorted, ms, side="right")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k >= 200, cs[k] / np.maximum(k, 1), np.nan)


def logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if len(p) == 0:
        return {}
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    rows = []
    ece = 0.0
    for b in range(bins):
        m = e == b
        if m.sum() == 0:
            continue
        rows.append({"bin": b, "n": int(m.sum()), "p_mean": float(p[m].mean()), "y_mean": float(y[m].mean())})
        ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"bins": rows, "ece": float(ece)}


def stage1(cls: str = "L") -> dict:
    hs = L_HS if cls == "L" else ("4h", "24h")
    hb = (R.H_MS if cls == "L" else {"4h": 14_400_000, "24h": DAY_MS})
    out: dict = {}
    for h in hs:
        p = V.OUT / "stage1" / cls / f"origins_{h}.parquet"
        if not p.exists():
            continue
        O = pl.read_parquet(p)
        ms = O["ms"].to_numpy().astype(np.int64)
        day = day_of(ms)
        seg = seg_of_ms(ms)
        y = O["lrv_next"].to_numpy().astype(float)
        rv = np.exp(y) - EPS
        up = O["UP"].to_numpy().astype(float)
        F = {m: O[f"f_{m}"].to_numpy().astype(float) if f"f_{m}" in O.columns else np.full(len(ms), np.nan) for m in ("M0", "M1", "M2", "M3", "M4", "M5", "M6")}
        LF = {m: (O[f"lf_{m}"].to_numpy().astype(float) if f"lf_{m}" in O.columns else np.log(F[m])) for m in F}
        P = {"P0": base_rate(ms, ms + hb[h], up), "P1": O["P1"].to_numpy().astype(float), "P2": O["P2"].to_numpy().astype(float)}
        d8 = np.isin(O["symbol"].to_numpy(), V.D8)
        res: dict = {"n": O.height, "up_rate": float(np.nanmean(up))}
        for sg in ("llm_in_sample", "clean_holdout"):
            s = seg == sg
            common = s & np.isfinite(y) & np.all([np.isfinite(F[m]) for m in ("M0", "M1", "M2", "M3", "M4")], axis=0)
            r: dict = {"n_common": int(common.sum())}
            ql = {m: np.where(common, qlike(rv, F[m]), np.nan) for m in ("M0", "M1", "M2", "M3", "M4")}
            mse = {m: np.where(common, (LF[m] - y) ** 2, np.nan) for m in ("M0", "M1", "M2", "M3", "M4")}
            r["qlike"] = {m: float(np.nanmean(v)) for m, v in ql.items()}
            r["mse_log"] = {m: float(np.nanmean(v)) for m, v in mse.items()}
            r["dm"] = {"M2_vs_M0": dm(ql["M2"], ql["M0"], day), "M3_vs_M2": dm(ql["M3"], ql["M2"], day), "M4_vs_M3": dm(ql["M4"], ql["M3"], day),
                       "M1_vs_M0": dm(ql["M1"], ql["M0"], day), "M2_vs_M1": dm(ql["M2"], ql["M1"], day),
                       "mse_M2_vs_M0": dm(mse["M2"], mse["M0"], day), "mse_M3_vs_M2": dm(mse["M3"], mse["M2"], day)}
            r["mz"] = {m: mz(y[common], LF[m][common], day[common]) for m in ("M0", "M1", "M2", "M3", "M4")}
            if cls == "L":
                cg = s & d8 & np.isfinite(y) & np.isfinite(F["M2"]) & np.isfinite(F["M5"]) & np.isfinite(F["M6"])
                q2, q5, q6 = (np.where(cg, qlike(rv, F[m]), np.nan) for m in ("M2", "M5", "M6"))
                r["garch_d8"] = {"qlike": {"M2": float(np.nanmean(q2)), "M5": float(np.nanmean(q5)), "M6": float(np.nanmean(q6))},
                                 "M2_vs_M5": dm(q2, q5, day), "M2_vs_M6": dm(q2, q6, day), "n": int(cg.sum())}
            cp = s & np.isfinite(up) & np.isfinite(P["P0"]) & np.isfinite(P["P1"]) & np.isfinite(P["P2"])
            ll = {k: np.where(cp, logloss(v, up), np.nan) for k, v in P.items()}
            br = {k: np.where(cp, (v - up) ** 2, np.nan) for k, v in P.items()}
            r["prob"] = {"n": int(cp.sum()), "up_rate": float(np.nanmean(up[cp])) if cp.any() else float("nan"),
                         "logloss": {k: float(np.nanmean(v)) for k, v in ll.items()}, "brier": {k: float(np.nanmean(v)) for k, v in br.items()},
                         "P2_vs_P1": dm(ll["P2"], ll["P1"], day), "P1_vs_P0": dm(ll["P1"], ll["P0"], day), "P2_vs_P0": dm(ll["P2"], ll["P0"], day),
                         "brier_P2_vs_P1": dm(br["P2"], br["P1"], day),
                         "rel": {k: reliability(np.where(cp, v, np.nan), up) for k, v in P.items()},
                         "share_p2_gt_05": float(np.mean(P["P2"][cp] > 0.5)) if cp.any() else float("nan")}
            res[sg] = r
        if cls == "L":   # GARCH choice for H-VOLTF-3: the better of M5/M6 on in-sample QLIKE
            g = res["llm_in_sample"]["garch_d8"]["qlike"]
            res["garch_pick"] = "M5" if g["M5"] <= g["M6"] else "M6"
        out[h] = res
    return out


# ====================================================================== grid aggregates
def active_days(st: np.ndarray) -> tuple[int, int]:
    """First / last day index with any trade in mode 0 (pooled)."""
    n = st[..., 0, :, 0].sum(axis=tuple(range(st.ndim - 3)))
    nz = np.where(n.sum(axis=0) > 0)[0] if n.ndim > 1 else np.where(n > 0)[0]
    return (int(nz[0]), int(nz[-1])) if len(nz) else (0, 0)


def hold_embargo(ho: np.ndarray, mode: int = 0) -> float:
    """p99 holding time (days) of in-sample trades from the log2-hour histogram (upper bin edge)."""
    h = ho[:, mode, 0, :].sum(axis=0)
    if h.sum() == 0:
        return 1.0
    c = np.cumsum(h) / h.sum()
    b = int(np.searchsorted(c, 0.99))
    hours = 2.0 ** b       # upper edge of bin b ([2^(b-1), 2^b) hours; bin 0 < 1 h)
    return hours / 24.0


def mean_r_boot(n_d: np.ndarray, s_d: np.ndarray, idx: np.ndarray) -> dict:
    n, s = n_d.sum(), s_d.sum()
    m = s / n if n > 0 else float("nan")
    B = s_d[idx].sum(1) / np.maximum(n_d[idx].sum(1), 1)
    se = float(B.std(ddof=1))
    t = m / se if se > 0 else float("nan")
    return {"mean_r": float(m), "n": int(n), "se": se, "t": float(t), "p_gt0": p_greater(t), "p_lt0": p_less(t),
            "lo95": float(np.quantile(B, 0.025)), "hi95": float(np.quantile(B, 0.975))}


def diff_boot(na: np.ndarray, sa: np.ndarray, nb: np.ndarray, sb: np.ndarray, idx: np.ndarray) -> dict:
    ma = sa.sum() / max(na.sum(), 1)
    mb = sb.sum() / max(nb.sum(), 1)
    Ba = sa[idx].sum(1) / np.maximum(na[idx].sum(1), 1)
    Bb = sb[idx].sum(1) / np.maximum(nb[idx].sum(1), 1)
    d = ma - mb
    se = float((Ba - Bb).std(ddof=1))
    t = d / se if se > 0 else float("nan")
    return {"diff": float(d), "a": float(ma), "b": float(mb), "na": int(na.sum()), "nb": int(nb.sum()), "se": se, "t": float(t),
            "p_gt0": p_greater(t), "p_lt0": p_less(t)}


def sharpe_diff_boot(xa: np.ndarray, xb: np.ndarray, idx: np.ndarray) -> dict:
    sa, sb = sharpe(xa), sharpe(xb)
    B = np.array([sharpe(xa[i]) - sharpe(xb[i]) for i in idx[:500]])
    se = float(np.nanstd(B, ddof=1))
    t = (sa - sb) / se if se > 0 else float("nan")
    return {"sr_a_ann": sa * math.sqrt(365), "sr_b_ann": sb * math.sqrt(365), "diff_ann": (sa - sb) * math.sqrt(365), "t": float(t), "p_gt0": p_greater(t)}


def seg_slices(d0: int, d1: int, day0: int) -> dict[str, slice]:
    cut = int((CUT_MS - day0) // DAY_MS)
    return {"llm_in_sample": slice(d0, min(cut, d1 + 1)), "clean_holdout": slice(max(cut, d0), d1 + 1)}


def grid_eval(cls: str, freq: str, E: float) -> dict:
    hdr, st, ho = R.load_out(f"grid_{cls}_{freq}")
    rules = hdr["rules"]
    modes = hdr["modes"]
    d0, d1 = active_days(st)
    sl = seg_slices(d0, d1, hdr["day0_ms"])
    P = st.sum(axis=0)                      # pooled over groups: (C, M, D, S)
    out: dict = {"freq": freq, "theta_med": hdr["theta_med"], "first_day": d0, "last_day": d1, "E_days": E, "modes": modes,
                 "hold_p99_days": hold_embargo(ho)}
    for sg, s in sl.items():
        nd = s.stop - s.start
        if nd < 20:
            continue
        idx = boot_idx(nd, E)
        r: dict = {"days": nd}
        for mi, m in enumerate(modes):
            n_d = P[:, mi, s, 0].sum(0)
            s_d = P[:, mi, s, 1].sum(0)
            r[m] = mean_r_boot(n_d, s_d, idx)
            r[m]["mean_vsr"] = float(P[:, mi, s, 3].sum() / max(P[:, mi, s, 0].sum(), 1))
            r[m]["stop_share"] = float(P[:, mi, s, 8].sum() / max(P[:, mi, s, 0].sum(), 1))
            ew = np.mean(P[:, mi, s, 1], axis=0)       # EW of rules: mean over rules of daily sum R
            r[m]["ew_sr_ann"] = sharpe(ew) * math.sqrt(365)
        # conditional split inside the U stream (H-VOLTF-9)
        n_all, s_all = P[:, 0, s, 0].sum(0), P[:, 0, s, 1].sum(0)
        for lab, (kn, ks) in {"50": (4, 5), "med": (6, 7)}.items():
            n_on, s_on = P[:, 0, s, kn].sum(0), P[:, 0, s, ks].sum(0)
            r[f"cond_{lab}"] = diff_boot(n_on, s_on, n_all - n_on, s_all - s_on, idx)
        # walk-level stream comparison (H-VOLTF-10)
        ew = {m: np.mean(P[:, mi, s, 1], axis=0) for mi, m in enumerate(modes)}
        r["sr_G50_vs_U"] = sharpe_diff_boot(ew["G50"], ew["U"], idx)
        r["sr_Gmed_vs_U"] = sharpe_diff_boot(ew["Gmed"], ew["U"], idx)
        r["mean_G50_vs_U"] = diff_boot(P[:, 1, s, 0].sum(0), P[:, 1, s, 1].sum(0), n_all, s_all, idx)
        r["mean_A50_vs_U"] = diff_boot(P[:, 2, s, 0].sum(0), P[:, 2, s, 1].sum(0), n_all, s_all, idx)
        # breakdowns (exploratory): by family / form / lookback / group, conditional split 50
        bd: dict = {}
        for key in ("family", "form", "n1"):
            vals = sorted({str(x[key]) for x in rules})
            bd[key] = {}
            for v in vals:
                cs = [i for i, x in enumerate(rules) if str(x[key]) == v]
                nu, su = P[cs, 0, s, 0].sum(0), P[cs, 0, s, 1].sum(0)
                no, so = P[cs, 0, s, 4].sum(0), P[cs, 0, s, 5].sum(0)
                bd[key][v] = {"U": mean_r_boot(nu, su, idx[:300]), "cond_50": diff_boot(no, so, nu - no, su - so, idx[:300]),
                              "G50": mean_r_boot(P[cs, 1, s, 0].sum(0), P[cs, 1, s, 1].sum(0), idx[:300])}
        for g in range(st.shape[0]):
            name = ("D8", "ALT")[g] if cls == "L" else "T"
            Pg = st[g]
            nu, su = Pg[:, 0, s, 0].sum(0), Pg[:, 0, s, 1].sum(0)
            no, so = Pg[:, 0, s, 4].sum(0), Pg[:, 0, s, 5].sum(0)
            bd.setdefault("group", {})[name] = {"U": mean_r_boot(nu, su, idx[:300]), "cond_50": diff_boot(no, so, nu - no, su - so, idx[:300]),
                                                "G50": mean_r_boot(Pg[:, 1, s, 0].sum(0), Pg[:, 1, s, 1].sum(0), idx[:300])}
        r["breakdown"] = bd
        # per rule (U, G50, A50 mean R and n) for the tables
        r["per_rule"] = {x["name"]: {m: [float(P[i, mi, s, 1].sum() / max(P[i, mi, s, 0].sum(), 1)), int(P[i, mi, s, 0].sum())] for mi, m in enumerate(modes)}
                         for i, x in enumerate(rules)}
        out[sg] = r
    return out


# ====================================================================== spec A / B
def spec_eval() -> dict:
    from ai_trader.research.trend_spec import paired

    p = R.RUST / "spec_trades.csv"
    t = pl.read_csv(p).filter(pl.col("why") != 3)
    t = t.with_columns((pl.col("entry_ms") // DAY_MS).alias("day"), ((pl.col("exit_ms") - pl.col("entry_ms")) / DAY_MS).alias("hold_d"))
    out: dict = {}
    for sig in ("zoo_ew", "tsmom_30d"):
        ts = t.filter(pl.col("signal") == sig)
        u = ts.filter(pl.col("mode") == "U")
        block = max(5.0, float(np.quantile(u["hold_d"].to_numpy(), 0.9))) if u.height else 5.0
        res: dict = {"block_days": block}
        for sg in ("llm_in_sample", "clean_holdout"):
            tseg = ts.filter((pl.col("entry_ms") >= CUT_MS) if sg == "clean_holdout" else (pl.col("entry_ms") < CUT_MS))
            if tseg.height == 0:
                continue
            dmin, dmax = int(tseg["day"].min()), int(tseg["day"].max())
            nd = dmax - dmin + 1
            idx = boot_idx(nd, block)

            def daily(df: pl.DataFrame, nd: int = nd, dmin: int = dmin) -> tuple[np.ndarray, np.ndarray]:
                n = np.zeros(nd)
                s_ = np.zeros(nd)
                d = df["day"].to_numpy() - dmin
                np.add.at(n, d, 1)
                np.add.at(s_, d, df["r"].to_numpy())
                return n, s_

            base = daily(tseg.filter(pl.col("mode") == "U"))
            vars_ = {m: daily(tseg.filter(pl.col("mode") == m)) for m in ("G50", "A50", "Gmed", "Amed", "H50")}
            pr = paired(base, vars_, idx)
            uu = tseg.filter(pl.col("mode") == "U")
            on = uu["p_entry"].to_numpy() > 0.5
            ud = uu["day"].to_numpy() - dmin
            n_on, s_on, n_off, s_off = (np.zeros(nd) for _ in range(4))
            np.add.at(n_on, ud[on], 1)
            np.add.at(s_on, ud[on], uu["r"].to_numpy()[on])
            np.add.at(n_off, ud[~on], 1)
            np.add.at(s_off, ud[~on], uu["r"].to_numpy()[~on])
            res[sg] = {"U": mean_r_boot(*base, idx), "paired": pr, "cond_50": diff_boot(n_on, s_on, n_off, s_off, idx),
                       "sr_H50_vs_U": sharpe_diff_boot(vars_["H50"][1], base[1], idx), "sr_G50_vs_U": sharpe_diff_boot(vars_["G50"][1], base[1], idx),
                       "n_by_mode": {m: int(tseg.filter(pl.col("mode") == m).height) for m in ("U", "G50", "A50", "Gmed", "Amed", "H50")},
                       "mean_vsr_U": float(uu["vsr"].mean()), "stop_share_U": float((uu["why"] == 1).mean())}
        out[sig] = res
    return out


# ====================================================================== BRK
def brk_eval(E: float) -> dict:
    hdr, st, _ = R.load_out("brk_L")
    modes = hdr["modes"]
    P = st.sum(axis=0)
    d0, d1 = active_days(st)
    out: dict = {"cfgs": [c["name"] for c in hdr["cfgs"]]}
    for sg, s in seg_slices(d0, d1, hdr["day0_ms"]).items():
        nd = s.stop - s.start
        idx = boot_idx(nd, E)
        r: dict = {}
        for mi, m in enumerate(modes):
            r[m] = mean_r_boot(P[:, mi, s, 0].sum(0), P[:, mi, s, 1].sum(0), idx)
        r["G50_vs_U"] = diff_boot(P[:, 1, s, 0].sum(0), P[:, 1, s, 1].sum(0), P[:, 0, s, 0].sum(0), P[:, 0, s, 1].sum(0), idx)
        r["per_cfg"] = {c["name"]: {m: [float(P[i, mi, s, 1].sum() / max(P[i, mi, s, 0].sum(), 1)), int(P[i, mi, s, 0].sum())] for mi, m in enumerate(modes)}
                        for i, c in enumerate(hdr["cfgs"])}
        out[sg] = r
    return out


# ====================================================================== DVOL diagnostic
def dvol_eval() -> dict:
    from ai_trader.research.trend_spec import dk_ols

    O = pl.read_parquet(V.OUT / "stage1" / "L" / "origins_24h.parquet")
    dv = pl.read_parquet(V.AUX / "dvol.parquet")
    out: dict = {}
    for sym, ent in (("BTCUSDT", "BTC"), ("ETHUSDT", "ETH")):
        o = O.filter(pl.col("symbol") == sym)
        d = dv.filter(pl.col("entity") == ent).sort("known_ts")
        kt = d["known_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        v = np.log(d["value"].to_numpy().astype(float))
        ms = o["ms"].to_numpy().astype(np.int64)

        def at(t: np.ndarray, kt: np.ndarray = kt, v: np.ndarray = v) -> np.ndarray:
            j = np.searchsorted(kt, t, side="right") - 1
            return np.where(j >= 0, v[np.maximum(j, 0)], np.nan)

        y = at(ms + DAY_MS) - at(ms)
        rv1d = np.exp(o["lrv_prev"].to_numpy().astype(float))
        vrp = 2 * at(ms) - 2 * math.log(100) + math.log(1 / 365) - np.log(rv1d)
        p = o["P2"].to_numpy().astype(float)
        res: dict = {}
        for sg in ("llm_in_sample", "clean_holdout"):
            m = (seg_of_ms(ms) == sg) & np.isfinite(y) & np.isfinite(p) & np.isfinite(vrp)
            if m.sum() < 30:
                continue
            r = dk_ols(np.column_stack([np.ones(m.sum()), p[m], vrp[m]]), y[m], day_of(ms[m]), lag=5)
            res[sg] = {"b_p": r["b"][1], "t_p": r["t"][1], "p_gt0": p_greater(r["t"][1]), "b_vrp": r["b"][2], "t_vrp": r["t"][2], "n": r["n"]}
        out[sym] = res
    return out


# ====================================================================== selection universe S: daily matrix
def s_matrix() -> dict:
    """Daily sum-R matrix of the 420 L rule-bars x {U, G50} (pooled over groups), plus trade counts."""
    cols, X, N, meta = [], [], [], []
    day0, last = None, 0
    first = 10**9
    for fq in FREQS:
        hdr, st, _ = R.load_out(f"grid_L_{fq}")
        P = st.sum(axis=0)
        day0 = hdr["day0_ms"]
        d0, d1 = active_days(st)
        first, last = min(first, d0), max(last, d1)
        for mi, m in enumerate(hdr["modes"][:2]):
            for i, rr in enumerate(hdr["rules"]):
                cols.append(f"{fq}|{rr['name']}|{m}")
                meta.append({"freq": fq, "rule": rr["name"], "family": rr["family"], "form": rr["form"], "n1": rr["n1"], "mode": m})
                X.append(P[i, mi, :, 1])
                N.append(P[i, mi, :, 0])
    X, N = np.array(X).T, np.array(N).T          # (D, K)
    return {"cols": cols, "meta": meta, "X": X, "N": N, "day0": day0, "first": first, "last": last}


def cpcv(X: np.ndarray, E: int, n_groups: int = 10, k: int = 2) -> dict:
    T = X.shape[0]
    edges = np.linspace(0, T, n_groups + 1).astype(int)
    groups = [np.arange(edges[i], edges[i + 1]) for i in range(n_groups)]
    paths: dict[int, list] = {g: [] for g in range(n_groups)}
    picks = []
    for comb in combinations(range(n_groups), k):
        test = np.zeros(T, bool)
        ban = np.zeros(T, bool)
        for g in comb:
            test[groups[g]] = True
            lo, hi = groups[g][0], groups[g][-1]
            ban[max(0, lo - E):min(T, hi + E + 1)] = True
        train = ~ban
        mu = X[train].mean(0)
        sd = X[train].std(0, ddof=1)
        sr = np.where(sd > 0, mu / np.where(sd > 0, sd, 1), -np.inf)
        best = int(np.argmax(sr))
        picks.append(best)
        for g in comb:
            paths[g].append(X[groups[g], best])
    n_paths = math.comb(n_groups - 1, k - 1)
    path_sr = []
    for j in range(n_paths):
        x = np.concatenate([paths[g][j] for g in range(n_groups)])
        path_sr.append(sharpe(x) * math.sqrt(365))
    return {"path_sr_ann": path_sr, "median": float(np.median(path_sr)), "n_pos": int(np.sum(np.array(path_sr) > 0)), "n_paths": n_paths,
            "picks": picks}


def purged_kfold(X: np.ndarray, E: int, k: int = 10) -> dict:
    T = X.shape[0]
    edges = np.linspace(0, T, k + 1).astype(int)
    oos, picks = [], []
    for i in range(k):
        lo, hi = edges[i], edges[i + 1]
        ban = np.zeros(T, bool)
        ban[max(0, lo - E):min(T, hi + E)] = True
        tr = ~ban
        mu, sd = X[tr].mean(0), X[tr].std(0, ddof=1)
        sr = np.where(sd > 0, mu / np.where(sd > 0, sd, 1), -np.inf)
        b = int(np.argmax(sr))
        picks.append(b)
        oos.append(X[lo:hi, b])
    x = np.concatenate(oos)
    m, t, n = nw_t(x)
    return {"oos_sr_ann": sharpe(x) * math.sqrt(365), "t_nw": t, "picks": picks}


def spa_rc(D: np.ndarray, block: float, n_boot: int = N_BOOT) -> dict:
    """White Reality Check and Hansen SPA (consistent) for H0: max_k E[d_k] <= 0; D is (T, K)."""
    T, K = D.shape
    idx = boot_idx(T, block, n_boot, SEED + 7)
    dbar = D.mean(0)
    # HAC-free bootstrap variance of each mean
    Bm = np.stack([D[i].mean(0) for i in idx])          # (B, K)
    om = Bm.std(0, ddof=1)
    om = np.where(om > 0, om, np.inf)
    # RC (non-studentised, as White 2000)
    V_rc = math.sqrt(T) * dbar.max()
    Vb_rc = (math.sqrt(T) * (Bm - dbar)).max(1)
    p_rc = float((Vb_rc >= V_rc).mean())
    # SPA (studentised, consistent recentring)
    tk = dbar / om
    thr = -math.sqrt(2 * math.log(math.log(T)))
    mu_c = np.where(tk >= thr, 0.0, dbar)
    V_spa = max(0.0, float(tk.max()))
    Vb = np.maximum(0.0, ((Bm - dbar + mu_c) / om).max(1))
    p_spa = float((Vb >= V_spa).mean())
    # Romano-Wolf stepdown (top 10)
    order = np.argsort(-tk)
    cen = (Bm - dbar) / om
    p_rw = {}
    prev = 0.0
    for j, kk in enumerate(order[:10]):
        mx = cen[:, order[j:]].max(1)
        prev = max(prev, float((mx >= tk[kk]).mean()))
        p_rw[int(kk)] = prev
    return {"p_rc": p_rc, "p_spa": p_spa, "best_k": int(order[0]), "best_t": float(tk[order[0]]), "best_dbar": float(dbar[order[0]]), "p_rw_top": p_rw, "K": K}


def meta_filter(X: np.ndarray, N: np.ndarray, day0_ms: int, first: int, last: int, n_rand: int = 1000) -> dict:
    """Trailing-12-month eligibility (Sharpe > 0, >= 7/12 positive months, >= 30 trades); EW of eligible configs' daily mean R."""
    dates = [datetime.fromtimestamp((day0_ms + d * DAY_MS) / 1000, UTC).date() for d in range(X.shape[0])]
    month = np.array([dt.year * 12 + dt.month - 1 for dt in dates])
    mr = np.where(N > 0, X / np.maximum(N, 1), 0.0)           # daily mean R per trade
    months = sorted(set(month[first:last + 1].tolist()))
    rng = np.random.default_rng(SEED)
    rows = []
    port_f, port_a, port_r, days_ = [], [], [], []
    rand_sel = []
    for m in months:
        tr = (month >= m - 12) & (month < m) & (np.arange(len(month)) >= first)
        if (month[first] > m - 12):        # need 12 full trailing months after the gate start
            continue
        dm_ = np.where((month == m) & (np.arange(len(month)) <= last))[0]
        if len(dm_) == 0:
            continue
        Xt, Nt = X[tr], N[tr]
        sd = Xt.std(0, ddof=1)
        srt = np.where(sd > 0, Xt.mean(0) / np.where(sd > 0, sd, 1), -1)
        msum = np.array([Xt[month[tr] == mm].sum(0) for mm in range(m - 12, m)])
        pos_m = (msum > 0).sum(0)
        elig = (srt > 0) & (pos_m >= 7) & (Nt.sum(0) >= 30)
        ne = int(elig.sum())
        rows.append({"month": m, "eligible": ne, "trades_elig": float(N[dm_][:, elig].sum()), "trades_all": float(N[dm_].sum())})
        port_a.append(mr[dm_].mean(1))
        port_f.append(mr[dm_][:, elig].mean(1) if ne else np.zeros(len(dm_)))
        rand_sel.append((dm_, ne))
        days_.append(dm_)
    if not rows:
        return {}
    pf, pa = np.concatenate(port_f), np.concatenate(port_a)
    dd = np.concatenate(days_)
    seg = np.where(day0_ms + dd * DAY_MS >= CUT_MS, 1, 0)
    mseg = [int(day0_ms + d_[0] * DAY_MS >= CUT_MS) for d_ in days_]
    res: dict = {"months": rows}
    for sgn, sg in ((0, "llm_in_sample"), (1, "clean_holdout")):
        m = seg == sgn
        if m.sum() < 20:
            continue
        rs = []
        for _ in range(n_rand):
            parts = []
            for dm_, ne in rand_sel:
                sel = rng.choice(X.shape[1], max(ne, 1), replace=False)
                parts.append(mr[dm_][:, sel].mean(1) if ne else np.zeros(len(dm_)))
            x = np.concatenate(parts)
            rs.append(sharpe(x[m]))
        rs = np.array(rs)
        idx = boot_idx(int(m.sum()), 5.0)
        srf = sharpe(pf[m])
        res[sg] = {"sr_filtered_ann": srf * math.sqrt(365), "sr_all_ann": sharpe(pa[m]) * math.sqrt(365),
                   "p_random": float(np.mean(rs >= srf)), "random_median_ann": float(np.nanmedian(rs) * math.sqrt(365)),
                   "random_p95_ann": float(np.nanquantile(rs, 0.95) * math.sqrt(365)), "paired": sharpe_diff_boot(pf[m], pa[m], idx),
                   "mean_daily_filtered": float(pf[m].mean()), "mean_daily_all": float(pa[m].mean()),
                   "trade_share": float(sum(r["trades_elig"] for r, s_ in zip(rows, mseg, strict=True) if s_ == sgn)
                                        / max(sum(r["trades_all"] for r, s_ in zip(rows, mseg, strict=True) if s_ == sgn), 1))}
    return res


def stability(X: np.ndarray, meta: list[dict], day0_ms: int, first: int, cut_day: int) -> dict:
    years = {}
    for d in range(first, cut_day):
        y = datetime.fromtimestamp((day0_ms + d * DAY_MS) / 1000, UTC).year
        years.setdefault(y, []).append(d)
    ys = sorted(y for y, v in years.items() if len(v) >= 60)
    U = [i for i, m in enumerate(meta) if m["mode"] == "U"]
    sr = {y: np.array([sharpe(X[years[y], i]) for i in range(X.shape[1])]) for y in ys}
    cells: dict = {}
    for i in U:
        m = meta[i]
        if m["form"] == "XO":
            continue
        cells.setdefault((m["freq"], m["family"], m["form"]), []).append(i)
    winners = {}
    for c, idx in cells.items():   # a cell-year without any trades (e.g. 4h bars before the 24 h gate starts) is skipped
        w = [meta[idx[int(np.nanargmax(sr[y][idx]))]]["n1"] for y in ys if np.isfinite(sr[y][idx]).any()]
        if len(w) >= 2:
            winners[c] = w

    def modal_share(w: dict) -> float:
        s = []
        for v in w.values():
            vals, cnt = np.unique(v, return_counts=True)
            s.append(cnt.max() / len(v))
        return float(np.mean(s))
    obs = modal_share(winners)
    rng = np.random.default_rng(SEED)
    sim = [modal_share({c: rng.choice([10, 30, 100], len(v)).tolist() for c, v in winners.items()}) for _ in range(2000)]
    rho = []
    for a, b in zip(ys[:-1], ys[1:], strict=True):
        ok = np.isfinite(sr[a]) & np.isfinite(sr[b])
        rho.append(float(spearmanr(sr[a][ok], sr[b][ok]).statistic) if ok.sum() > 10 else float("nan"))
    return {"years": ys, "modal_share": obs, "modal_chance_mean": float(np.mean(sim)), "p_modal": float(np.mean(np.array(sim) >= obs)),
            "spearman_consecutive": rho, "spearman_mean": float(np.nanmean(rho)), "n_cells": len(cells),
            "winners_sample": {"|".join(k): v for k, v in list(winners.items())[:12]}}


def anchored_wf(X: np.ndarray, day0_ms: int, first: int, cut_day: int, last: int) -> dict:
    def d_of(y: int, mth: int = 1) -> int:
        return int((int(datetime(y, mth, 1, tzinfo=UTC).timestamp() * 1000) - day0_ms) // DAY_MS)

    tests = [(2023, d_of(2023), d_of(2024)), (2024, d_of(2024), d_of(2025)), (2025, d_of(2025), d_of(2026)), (2026, d_of(2026), cut_day)]
    oos, ew, picks = [], [], []
    for y, a, b in tests:
        tr = X[first:a]
        sd = tr.std(0, ddof=1)
        sr = np.where(sd > 0, tr.mean(0) / np.where(sd > 0, sd, 1), -np.inf)
        k = int(np.argmax(sr))
        picks.append((y, k))
        oos.append(X[a:b, k])
        ew.append(X[a:b].mean(1))
    x, e = np.concatenate(oos), np.concatenate(ew)
    idx = boot_idx(len(x), 5.0)
    B = np.array([sharpe(x[i]) for i in idx[:1000]])
    se = float(np.nanstd(B, ddof=1))
    srx = sharpe(x)
    tr = X[first:cut_day]
    sd = tr.std(0, ddof=1)
    k_all = int(np.argmax(np.where(sd > 0, tr.mean(0) / np.where(sd > 0, sd, 1), -np.inf)))
    hx = X[cut_day:last + 1, k_all]
    hidx = boot_idx(len(hx), 5.0)
    hB = np.array([sharpe(hx[i]) for i in hidx[:1000]])
    hse = float(np.nanstd(hB, ddof=1))
    return {"oos_sr_ann": srx * math.sqrt(365), "t": srx / se if se > 0 else float("nan"), "p_gt0": p_greater(srx / se) if se > 0 else float("nan"),
            "vs_ew": sharpe_diff_boot(x, e, idx), "picks": picks, "holdout_pick": k_all, "holdout_sr_ann": sharpe(hx) * math.sqrt(365),
            "holdout_t": sharpe(hx) / hse if hse > 0 else float("nan"), "holdout_p_gt0": p_greater(sharpe(hx) / hse) if hse > 0 else float("nan")}


def validation(E: float) -> dict:
    from ai_trader.research.trend_spec import deflated_sharpe, pbo_cscv

    S_ = s_matrix()
    X, N, meta = S_["X"], S_["N"], S_["meta"]
    first, last, day0 = S_["first"], S_["last"], S_["day0"]
    cut_day = int((CUT_MS - day0) // DAY_MS)
    Xi = X[first:cut_day]
    Ei = int(math.ceil(E))
    out: dict = {"K": X.shape[1], "E_days": Ei, "first_day": first, "cut_day": cut_day}
    out["cpcv"] = cpcv(Xi, Ei)
    out["cpcv"]["pick_names"] = sorted({S_["cols"][k] for k in out["cpcv"]["picks"]})
    out["kfold"] = purged_kfold(Xi, Ei)
    out["pbo"] = pbo_cscv(Xi, 16)
    sd = Xi.std(0, ddof=1)
    srs = np.where(sd > 0, Xi.mean(0) / np.where(sd > 0, sd, 1), np.nan)
    best = int(np.nanargmax(srs))
    var_sr = float(np.nanvar(srs))
    out["best"] = {"name": S_["cols"][best], "sr_ann": float(srs[best] * math.sqrt(365)), "dsr_840": deflated_sharpe(Xi[:, best], 840, var_sr),
                   "dsr_3202": deflated_sharpe(Xi[:, best], 3202, var_sr)}
    hx = X[cut_day:last + 1, best]
    hidx = boot_idx(len(hx), 5.0)
    hB = np.array([sharpe(hx[i]) for i in hidx[:1000]])
    hse = float(np.nanstd(hB, ddof=1))
    out["best"]["holdout_sr_ann"] = sharpe(hx) * math.sqrt(365)
    out["best"]["holdout_p_gt0"] = p_greater(sharpe(hx) / hse) if hse > 0 else float("nan")
    # SPA / RC on G50 - U (420 pairs)
    iU = {(m["freq"], m["rule"]): i for i, m in enumerate(meta) if m["mode"] == "U"}
    iG = {(m["freq"], m["rule"]): i for i, m in enumerate(meta) if m["mode"] == "G50"}
    keys = sorted(iU)
    D = np.column_stack([X[:, iG[k]] - X[:, iU[k]] for k in keys])
    sp = spa_rc(D[first:cut_day], max(E, 1.0))
    sp["best_name"] = "|".join(keys[sp["best_k"]])
    sp["p_rw_top"] = {"|".join(keys[k]): v for k, v in sp["p_rw_top"].items()}
    dh = D[cut_day:last + 1, sp["best_k"]]
    m_, t_, n_ = nw_t(dh)
    sp["holdout_best"] = {"mean": m_, "t": t_, "p_gt0": p_greater(t_), "n": n_}
    sph = spa_rc(D[cut_day:last + 1], max(E, 1.0))
    sp["holdout_spa"] = {"p_spa": sph["p_spa"], "p_rc": sph["p_rc"]}
    out["spa"] = sp
    out["wf"] = anchored_wf(X, day0, first, cut_day, last)
    out["meta_filter"] = meta_filter(X, N, day0, first, last)
    out["stability"] = stability(X, meta, day0, first, cut_day)
    return out


# ====================================================================== driver
def evaluate() -> dict:
    res: dict = {"as_of": V.AS_OF.isoformat(), "stage1": stage1("L"), "stage1_T": stage1("T")}
    # embargo from the in-sample holding times of the U streams (all L bars), >= max(h) + 1 day
    Es = {}
    for fq in FREQS:
        _, _, ho = R.load_out(f"grid_L_{fq}")
        Es[fq] = hold_embargo(ho)
    E = math.ceil(max(max(Es.values()), 1.0)) + 1
    res["embargo"] = {"p99_hold_days": Es, "E_days": E}
    res["grid"] = {fq: grid_eval("L", fq, E) for fq in FREQS}
    res["grid_T"] = {fq: grid_eval("T", fq, E) for fq in ("1h", "4h") if (R.RUST / f"grid_T_{fq}.json").exists()}
    res["spec"] = spec_eval()
    res["brk"] = brk_eval(E)
    res["dvol"] = dvol_eval()
    res["validation"] = validation(E)
    EVAL.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evaluate", "record", "stage1"])
    a = ap.parse_args(argv)
    if a.cmd == "evaluate":
        evaluate()
    elif a.cmd == "stage1":
        print(json.dumps(stage1("L"), indent=1, default=float)[:20000])
    else:
        from ai_trader.research.voltf_verdicts import record_all

        record_all(json.loads(EVAL.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
