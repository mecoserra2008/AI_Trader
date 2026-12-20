"""INTX H-INTX-10: BTC - T2 alt lower-tail dependence in falling vs rising market-OI regimes.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_tail run    -> data/research/intx/h10.json

Returns: L panel z (1h, 4h) of BTC and each T2 alt (SOL, XRP, DOGE, SUI, HYPE; tier-2 days only from 2024-12).
Market OI = sum over L symbols of OI x price; regime of return bar t = sign of the 24 h change of log market OI known at
the start of the bar (t-1), computed over the symbols present at both ends. Pseudo-observations = ranks within segment
(IS / holdout) per pair. Clayton copula (primary, lambda_L = 2^(-1/theta)) and t copula (reported) by ML per pair and
regime. Statistic = mean over pairs of lambda_L(falling) - lambda_L(rising); moving-block bootstrap of 1-day blocks.
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl
from scipy import optimize, stats
from scipy.special import gammaln

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import CUT_MS, L_UNIV, T2_ALTS, load_panel

BACK = {"1h": 24, "4h": 6}
DAYBARS = {"1h": 24, "4h": 6}
TDF = (2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0)


# ------------------------------------------------------------------ copulas (pure, tested)


def clayton_ll(theta: float, u: np.ndarray, v: np.ndarray) -> float:
    lu, lv = np.log(u), np.log(v)
    s = np.exp(-theta * lu) + np.exp(-theta * lv) - 1
    return float((np.log1p(theta) - (1 + theta) * (lu + lv) - (2 + 1 / theta) * np.log(s)).sum())


def clayton_fit(u: np.ndarray, v: np.ndarray) -> float:
    r = optimize.minimize_scalar(lambda th: -clayton_ll(th, u, v), bounds=(1e-3, 20.0), method="bounded",
                                 options={"xatol": 1e-4})
    return float(r.x)


def clayton_lambda(theta: float) -> float:
    return float(2 ** (-1 / theta)) if theta > 0 else 0.0


def t_copula_fit(u: np.ndarray, v: np.ndarray) -> dict:
    tau = stats.kendalltau(u, v).statistic
    rho = float(np.sin(np.pi * tau / 2))
    best = None
    for nu in TDF:
        x, y = stats.t.ppf(u, nu), stats.t.ppf(v, nu)
        q = (x * x - 2 * rho * x * y + y * y) / (1 - rho * rho)
        l2 = (gammaln((nu + 2) / 2) - gammaln(nu / 2) - np.log(nu * np.pi) - 0.5 * np.log(1 - rho * rho)
              - (nu + 2) / 2 * np.log1p(q / nu))
        l1 = stats.t.logpdf(x, nu) + stats.t.logpdf(y, nu)
        ll = float((l2 - l1).sum())
        if best is None or ll > best[0]:
            best = (ll, nu)
    nu = best[1]
    lam = float(2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1))
    return {"rho": rho, "nu": nu, "lambda_L": lam}


def pseudo(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x) / (len(x) + 1)


# ------------------------------------------------------------------ data


def market_regime(df: pl.DataFrame, tf: str) -> tuple[np.ndarray, np.ndarray]:
    """(ts, d log market OI over BACK bars, known at ts) on the BTC grid."""
    k = BACK[tf]
    w = df.filter(pl.col("symbol").is_in(list(L_UNIV))).select("symbol", "ts", pl.col("oiusd").fill_nan(None)).pivot(
        on="symbol", index="ts", values="oiusd").sort("ts")
    ts = w["ts"].to_numpy()
    M = w.drop("ts").to_numpy().astype(float)
    now, past = M[k:], M[:-k]
    both = np.isfinite(now) & np.isfinite(past)
    d = np.log(np.where(both, now, 0).sum(1) / np.where(both, past, 0).sum(1))
    d[both.sum(1) < 3] = np.nan
    return ts, np.r_[np.full(k, np.nan), d]


def pairs_data(tf: str) -> dict:
    df = load_panel(tf)
    rts, rd = market_regime(df, tf)
    btc = df.filter(pl.col("symbol") == "BTCUSDT").sort("ts").select("ts", pl.col("z").fill_nan(None).alias("zb"))
    out = {}
    for s in T2_ALTS:
        g = df.filter(pl.col("symbol") == s).sort("ts").select("ts", pl.col("z").fill_nan(None).alias("za"), "in_t2")
        j = g.join(btc, on="ts", how="inner").sort("ts")
        ts = j["ts"].to_numpy()
        za = j["za"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        zb = j["zb"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        # regime known at the start of bar t = value at the previous grid row
        idx = np.searchsorted(rts, ts, side="left") - 1
        reg = np.where(idx >= 0, rd[np.maximum(idx, 0)], np.nan)
        ok = np.isfinite(za) & np.isfinite(zb) & np.isfinite(reg) & j["in_t2"].to_numpy().astype(bool)
        out[s] = {"ts": ts[ok], "zb": zb[ok], "za": za[ok], "fall": reg[ok] < 0}
    return out


def stat(P: dict, rows: dict[str, np.ndarray] | None = None) -> tuple[float, dict]:
    diffs, det = [], {}
    for s, d in P.items():
        r = rows[s] if rows is not None else np.arange(len(d["u"]))
        u, v, f = d["u"][r], d["v"][r], d["fall"][r]
        if f.sum() < 100 or (~f).sum() < 100:
            continue
        lf = clayton_lambda(clayton_fit(u[f], v[f]))
        lr = clayton_lambda(clayton_fit(u[~f], v[~f]))
        diffs.append(lf - lr)
        det[s] = {"lambda_fall": lf, "lambda_rise": lr, "n_fall": int(f.sum()), "n_rise": int((~f).sum())}
    return (float(np.mean(diffs)) if diffs else float("nan")), det


def segment_eval(D: dict, seg: str, tf: str, reps: int, seed: int = 0) -> dict:
    P = {}
    for s, d in D.items():
        m = d["ts"] < CUT_MS if seg == "is" else d["ts"] >= CUT_MS
        if m.sum() < 300:
            continue
        P[s] = {"u": pseudo(d["zb"][m]), "v": pseudo(d["za"][m]), "fall": d["fall"][m], "ts": d["ts"][m]}
    obs, det = stat(P)
    tcop = {}
    for s, d in P.items():
        f = d["fall"]
        tcop[s] = {"fall": t_copula_fit(d["u"][f], d["v"][f]), "rise": t_copula_fit(d["u"][~f], d["v"][~f])}
    t_diff = float(np.mean([tcop[s]["fall"]["lambda_L"] - tcop[s]["rise"]["lambda_L"] for s in tcop])) if tcop else np.nan
    out = {"stat_clayton": obs, "pairs": det, "t_copula": tcop, "stat_t": t_diff}
    if reps and P:
        rng = np.random.default_rng(seed)
        days = {s: d["ts"] // 86_400_000 for s, d in P.items()}
        allday = np.unique(np.concatenate(list(days.values())))
        boot = []
        for _ in range(reps):
            pick = rng.choice(allday, size=len(allday), replace=True)
            rows = {}
            for s, dd in days.items():
                order = np.argsort(dd, kind="stable")
                sd = dd[order]
                lo = np.searchsorted(sd, pick, "left")
                hi = np.searchsorted(sd, pick, "right")
                rows[s] = np.concatenate([order[a:b] for a, b in zip(lo, hi)]) if len(lo) else np.array([], int)
            boot.append(stat(P, rows)[0])
        boot = np.array(boot)
        out["boot_mean"] = float(np.nanmean(boot))
        out["boot_se"] = float(np.nanstd(boot))
        out["p_gt"] = float((1 + np.sum(boot <= 0)) / (len(boot) + 1))
        out["p_lt"] = float((1 + np.sum(boot >= 0)) / (len(boot) + 1))
    return out


def run(reps: int = 499) -> dict:
    out = {}
    for tf in ("1h", "4h"):
        D = pairs_data(tf)
        out[tf] = {"is": segment_eval(D, "is", tf, reps), "ho": segment_eval(D, "ho", tf, 0)}
        print(tf, out[tf]["is"]["stat_clayton"], out[tf]["is"].get("p_gt"), out[tf]["ho"]["stat_clayton"], flush=True)
    # verdict per TF and overall (both TFs must agree for supports)
    v = {}
    for tf in out:
        i, h = out[tf]["is"], out[tf]["ho"]
        if i["stat_clayton"] > 0 and i["p_gt"] < 0.05:
            vi = "supports"
        elif i["stat_clayton"] < 0 and i["p_lt"] < 0.05:
            vi = "contradicts"
        else:
            vi = "inconclusive"
        vh = "supports" if (vi == "supports" and h["stat_clayton"] > 0) else (
            "contradicts" if (vi == "contradicts" and h["stat_clayton"] < 0) else "inconclusive")
        v[tf] = {"llm_in_sample": vi, "clean_holdout": vh}
    out["verdict_by_tf"] = v
    agg = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        vals = [v[tf][seg] for tf in v]
        agg[seg] = vals[0] if len(set(vals)) == 1 else "inconclusive"
    out["verdict"] = agg
    C.save_json("h10.json", out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--reps", type=int, default=499)
    a = ap.parse_args(argv)
    print(run(a.reps)["verdict"])


if __name__ == "__main__":
    main()
