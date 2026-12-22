"""ACFR simulation null: a single-H rough log-volatility panel (fractional OU, common + idiosyncratic factors, Student-t(4)
returns, log-RV measurement noise) on the real 2021-2026 hourly calendar, labelled by the SAME rules as the data (v0
labeller on simulated daily closes, spec A trend_zoo on simulated 4h bars, the MODX stage-1 t-HMM / MS-AR filters with
the BTC holdout-fold parameters on simulated 4h z, the real weekend / US-session calendar). The statistics of the data
(H by regime, within-regime lrv ACF contrasts, monthly H dispersion) are recomputed on each replication.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.sim run [reps]   -> res/sim.json
"""

from __future__ import annotations

import json
import math
import pickle
import sys
import time

import numpy as np
from scipy import stats as st
from scipy.signal import lfilter

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import part2 as P2
from ai_trader.research.acfr import stats as S

RES = D.OUT / "res"
HOUR = 3_600_000
N_ASSETS = 20
T_END = 1797638400000 + 86_400_000           # end of the stored data (2026-12-20 00:00 UTC)
TS_H = D.T0_MS + np.arange(int((T_END - D.T0_MS) // HOUR)) * HOUR


def fou_unit(n: int, H: float, lam: float, rng) -> np.ndarray:
    e = S.fgn(n + 3000, H, rng)
    x = lfilter([1.0], [1.0, -(1 - lam)], e)[3000:]
    return (x - x.mean()) / x.std()


def calibrate(mom: dict, H: float, seed: int = 5) -> dict:
    """Grid over mean reversion lam and noise sd: match median per-asset sd, rho1 and rho24 of hourly lrv (IS)."""
    rng = np.random.default_rng(seed)
    best = None
    n = 40000
    for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2):
        u = fou_unit(n, H, lam, rng)
        for ns in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            vx = (mom["sd"] ** 2 - ns ** 2) / 4.0
            if vx <= 0:
                continue
            lrv = 2 * math.sqrt(vx) * u + ns * rng.standard_normal(n)
            r1 = np.corrcoef(lrv[1:], lrv[:-1])[0, 1]
            r24 = np.corrcoef(lrv[24:], lrv[:-24])[0, 1]
            err = (r1 - mom["rho1"]) ** 2 + (r24 - mom["rho24"]) ** 2
            if best is None or err < best["err"]:
                best = {"lam": lam, "noise": ns, "sd_x": math.sqrt(vx), "rho1": float(r1), "rho24": float(r24), "err": float(err)}
    best["H"] = H
    return best


def modx_params() -> dict:
    with open(D.ROOT / "data" / "research" / "modx" / "stage1" / "BTCUSDT_4h.pkl", "rb") as fh:
        o = pickle.load(fh)
    hm = [m for m in o["info"]["models"]["R-HMM-T2-z"] if m["fold"] == "holdout"][0]
    ms = [m for m in o["info"]["models"]["R-MSAR1-z"] if m["fold"] == "holdout"][0]["params"]
    return {"hmm": {"mu": hm["mu"], "sd": hm["sd"], "nu": hm["nu"], "dur": hm["durations"]}, "msar": ms}


def hmm_filter(z: np.ndarray, p: dict) -> np.ndarray:
    mu, sd, nu, dur = (np.array(p[k], float) for k in ("mu", "sd", "nu", "dur"))
    order = np.argsort(sd)
    mu, sd, nu, dur = mu[order], sd[order], nu[order], dur[order]
    pii = 1 - 1 / np.maximum(dur, 1.0001)
    P = np.array([[pii[0], 1 - pii[0]], [1 - pii[1], pii[1]]])
    zz = np.nan_to_num(z)
    L = np.column_stack([st.t.pdf((zz - mu[k]) / sd[k], nu[k]) / sd[k] for k in range(2)])
    f = np.array([0.5, 0.5])
    out = np.empty(len(z), np.int8)
    for t in range(len(z)):
        pr = f @ P
        if np.isfinite(z[t]):
            pr = pr * L[t]
        f = pr / pr.sum()
        out[t] = np.argmax(f)
    return out


def msar_filter(z: np.ndarray, p: dict) -> np.ndarray:
    c = np.array([p["const[0]"], p["const[1]"]])
    s2 = np.array([p["sigma2[0]"], p["sigma2[1]"]])
    ph = np.array([p["ar.L1[0]"], p["ar.L1[1]"]])
    P = np.array([[p["p[0->0]"], 1 - p["p[0->0]"]], [p["p[1->0]"], 1 - p["p[1->0]"]]])
    hi = int(np.argmax(s2))
    zz = np.nan_to_num(z)
    f = np.array([0.5, 0.5])
    out = np.empty(len(z), np.int8)
    for t in range(1, len(z)):
        pr = f @ P
        m = c + ph * zz[t - 1]
        pr = pr * np.exp(-0.5 * (zz[t] - m) ** 2 / s2) / np.sqrt(s2)
        f = pr / max(pr.sum(), 1e-300)
        out[t] = 1 if np.argmax(f) == hi else 0
    out[0] = 0
    return out


def simulate_panel(cal: dict, rng, mp: dict, mom: dict) -> list[dict]:
    """One replication: N_ASSETS assets on the real hourly grid. Returns per-asset dicts with 1h / 4h / 1d arrays."""
    import polars as pl

    from ai_trader.research.frame import enrich_bars
    from ai_trader.research.regimes import label
    from ai_trader.strategies import trend_zoo

    n = len(TS_H)
    H, lam = cal["H"], cal["lam"]
    cx, ce = max(min(mom["corr_lrv"], 0.95), 0.0), max(min(mom["corr_ret"], 0.95), 0.0)
    xc = fou_unit(n, H, lam, rng)
    ec = rng.standard_t(4, n) / math.sqrt(2.0)
    g5 = ((((TS_H // 86_400_000) + 3) % 7) >= 5).astype(np.int8)
    g6 = D.us_session(TS_H)
    out = []
    for i in range(N_ASSETS):
        x = math.sqrt(cx) * xc + math.sqrt(1 - cx) * fou_unit(n, H, lam, rng)
        logsig = -4.0 + cal["sd_x"] * x                       # hourly log sigma (level irrelevant)
        lrv = 2 * logsig + cal["noise"] * rng.standard_normal(n)
        eps = math.sqrt(ce) * ec + math.sqrt(1 - ce) * rng.standard_t(4, n) / math.sqrt(2.0)
        r = np.exp(logsig) * eps
        lc = np.cumsum(r)
        rv = np.exp(lrv)
        # 4h and daily bars
        k4 = n // 4 * 4
        c4 = lc[3:k4:4]
        r4 = np.r_[np.nan, np.diff(c4)]
        lrv4 = np.log(rv[:k4].reshape(-1, 4).sum(1))
        ts4 = TS_H[:k4:4]
        kd = n // 24 * 24
        cd = lc[23:kd:24]
        rvd = rv[:kd].reshape(-1, 24).sum(1)
        tsd = TS_H[:kd:24]
        # v0 labels on daily closes
        fd = pl.DataFrame({"event_ts": tsd, "close": np.exp(cd)}).with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
        fd = fd.with_columns((pl.col("event_ts") + pl.duration(days=1)).alias("close_ts"))
        fd = label(enrich_bars(fd), bar_hours=24.0)
        vs = np.array([{"low": 0, "normal": 1, "high": 2}.get(v, -1) if v else -1 for v in fd["vol_state"].to_list()], np.int8)
        g2d = np.r_[-1, vs[:-1]].astype(np.int8)               # label at the day open = previous close
        # 4h: trend (s_zoo at the last close <= open), HMM / MS-AR filtered states on z4
        h4 = np.exp(np.maximum.reduceat(lc[:k4], np.arange(0, k4, 4)))
        l4 = np.exp(np.minimum.reduceat(lc[:k4], np.arange(0, k4, 4)))
        o4 = np.exp(np.r_[lc[0], c4[:-1]])
        f4 = pl.DataFrame({"event_ts": ts4, "open": o4, "high": h4, "low": l4, "close": np.exp(c4)}).with_columns(
            pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
        f4 = f4.with_columns((pl.col("event_ts") + pl.duration(hours=4)).alias("close_ts"))
        f4 = enrich_bars(f4)
        s4 = trend_zoo.ensemble(f4, 6).to_numpy().astype(float)
        z4 = f4["z"].to_numpy().astype(float)
        st3 = hmm_filter(z4, mp["hmm"])
        st4 = msar_filter(z4, mp["msar"])
        g7_4 = np.where(np.isfinite(s4), (np.abs(s4) >= D.TREND_TH).astype(np.int8), -1).astype(np.int8)
        prev = lambda a, fill: np.r_[fill, a[:-1]].astype(np.int8)
        g3_4, g4_4, g7o = prev(st3, -1), prev(st4, -1), prev(g7_4, -1)
        # hourly labels
        dix = np.minimum(np.arange(n) // 24, len(g2d) - 1)
        i4 = np.minimum(np.arange(n) // 4, len(g3_4) - 1)
        a = {"ts_h": TS_H, "lrv_h": lrv, "x_h": 0.5 * lrv, "absr_h": np.abs(r), "g2_h": g2d[dix],
             "g3_h": g3_4[i4], "g4_h": g4_4[i4], "g5_h": g5, "g6_h": g6, "g7_h": g7o[i4],
             "ts_4": ts4, "lrv_4": lrv4, "g2_4": g2d[np.minimum(np.arange(len(ts4)) // 6, len(g2d) - 1)],
             "g3_4": g3_4, "g4_4": g4_4, "g7_4": g7o, "g5_4": ((((ts4 // 86_400_000) + 3) % 7) >= 5).astype(np.int8),
             "ts_d": tsd, "x_d": 0.5 * np.log(rvd), "g2_d": g2d,
             "g7_d": g7o[np.minimum(np.arange(len(tsd)) * 6, len(g7o) - 1)],
             "g3_d": g3_4[np.minimum(np.arange(len(tsd)) * 6, len(g3_4) - 1)],
             "g4_d": g4_4[np.minimum(np.arange(len(tsd)) * 6, len(g4_4) - 1)]}
        out.append(a)
    return out


def within_acf(series: list[np.ndarray], labs: list[np.ndarray], tss: list[np.ndarray], nv: int, K: int = 20) -> np.ndarray:
    """IS pooled within-regime ACF rho[value, k] (ratio of sums, standardised per asset / value)."""
    A = np.zeros((nv, K))
    B = np.zeros((nv, K))
    for x, lab, ts in zip(series, labs, tss):
        m = ts < D.CUTOFF_MS
        x, lab = x[m], lab[m]
        for v in range(nv):
            ing = (lab == v) & np.isfinite(x)
            if ing.sum() < 100:
                continue
            e = np.where(ing, (x - x[ing].mean()) / x[ing].std(), np.nan)
            fin = np.isfinite(e)
            for k in range(1, K + 1):
                ok = fin[k:] & fin[:-k]
                p, q = e[k:][ok], e[:-k][ok]
                A[v, k - 1] += np.sum(p * q)
                B[v, k - 1] += np.sum(0.5 * (p * p + q * q))
    return A / np.where(B > 0, B, np.nan)


def rep_stats(panel: list[dict]) -> dict:
    out = {}
    # H by regime (daily origin / hourly origin), IS range R per family
    pdl = [{"ts": a["ts_d"], "x": a["x_d"], "g2": a["g2_d"], "g7": a["g7_d"], "g3": a["g3_d"], "g4": a["g4_d"]} for a in panel]
    Cd = P2.h_contrib(pdl, P2.DS_DAY, P2.FAM_DAY, S.DAY)
    phr = [{"ts": a["ts_h"], "x": a["x_h"], **{f: a[f + "_h"] for f in P2.FAM_HOUR}} for a in panel]
    Ch = P2.h_contrib(phr, P2.DS_HOUR, P2.FAM_HOUR, HOUR)
    isd = np.flatnonzero(P2.IS_DAYS)
    for nm, C, Ds, fams in (("daily", Cd, P2.DS_DAY, P2.FAM_DAY), ("hourly", Ch, P2.DS_HOUR, P2.FAM_HOUR)):
        for f in fams:
            Sf, Nf = C[f]
            Hs = np.array([P2.H_of(Sf[v], Nf[v], Ds, isd) for v in range(Sf.shape[0])])
            fin = Hs[np.isfinite(Hs)]
            out[f"H_{nm}_{f}_R"] = float(fin.max() - fin.min()) if len(fin) >= 2 else float("nan")
        Sa, Na = C["all"]
        out[f"H_{nm}_all"] = P2.H_of(Sa[0], Na[0], Ds, isd)
    # within-regime lrv ACF contrasts (H-ACFR-2 simulated null for G2 / G3), 1h and 4h: max |pairwise diff| of rho1 / Q20
    for fq, key in (("1h", "h"), ("4h", "4")):
        for f in ("g2", "g3"):
            nv = 3 if f == "g2" else 2
            rho = within_acf([a[f"lrv_{key}"] for a in panel], [a[f"{f}_{key}"] for a in panel],
                             [a[f"ts_{key}" if key == "4" else "ts_h"] for a in panel], nv)
            r1, q20 = rho[:, 0], np.nansum(rho, 1)
            out[f"acf_{fq}_{f}_rho1_maxdiff"] = float(np.nanmax(r1) - np.nanmin(r1))
            out[f"acf_{fq}_{f}_q20_maxdiff"] = float(np.nanmax(q20) - np.nanmin(q20))
    # monthly H dispersion (between-month var / within-month bootstrap var) on 4 simulated assets
    rows = []
    rng = np.random.default_rng(int(abs(out["H_daily_all"]) * 1e6) % 2**31)
    for a in panel[:4]:
        mo = P2.month_of(a["ts_h"])
        m_is = a["ts_h"] < D.CUTOFF_MS
        hs, wv = [], []
        for m in np.unique(mo[m_is]):
            xl = a["x_h"][(mo == m)]
            ss, nn = S.struct_m(xl, P2.DS_MONTH, 2.0)
            hs.append(S.slope_H(ss / np.maximum(nn, 1), P2.DS_MONTH))
            hb = []
            n = len(xl)
            for _ in range(20):
                stt = rng.integers(0, n - 72 + 1, int(math.ceil(n / 72)))
                sb = []
                for Dd in P2.DS_MONTH:
                    inc = np.r_[(xl[Dd:] - xl[:-Dd]) ** 2, np.zeros(Dd)]
                    c = np.r_[0.0, np.cumsum(inc)]
                    sb.append(np.sum(c[stt + 72 - Dd] - c[stt]) / (len(stt) * (72 - Dd)))
                hb.append(S.slope_H(np.array(sb), P2.DS_MONTH))
            wv.append(np.var(hb))
        rows.append((np.var(hs, ddof=1), np.mean(wv)))
    out["monthly_disp_ratio"] = float(np.mean([r[0] for r in rows]) / np.mean([r[1] for r in rows]))
    return out


def run(reps: int = 200) -> dict:
    p2 = json.loads((RES / "p2.json").read_text(encoding="utf-8"))
    mom = p2["moments"]
    cal = calibrate(mom, float(mom["H_daily"]))
    print("calibration", cal, flush=True)
    mp = modx_params()
    path = RES / "sim_reps.jsonl"
    done = sum(1 for _ in open(path, encoding="utf-8")) if path.exists() else 0
    for r in range(done, reps):
        t0 = time.time()
        rng = np.random.default_rng(1000 + r)
        panel = simulate_panel(cal, rng, mp, mom)
        s = rep_stats(panel)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(s) + "\n")
        print(f"rep {r} {time.time() - t0:.0f}s H_daily {s['H_daily_all']:.3f} H_hourly {s['H_hourly_all']:.3f}", flush=True)
        del panel
    reps_ = [json.loads(l) for l in open(path, encoding="utf-8")]
    keys = reps_[0].keys()
    summ = {k: {"p95": float(np.nanpercentile([x[k] for x in reps_], 95)), "median": float(np.nanmedian([x[k] for x in reps_]))}
            for k in keys}
    out = {"calibration": cal, "moments": mom, "reps": len(reps_), "summary": summ}
    (RES / "sim.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    return out


def run_ii(reps: int = 50) -> dict:
    """Reported variant (not the registered null): indirect inference on H so that the SIMULATED daily structure-function
    H matches the data's pooled IS daily H (the registered null plugs the data H in directly, which the hourly-to-daily
    aggregation biases upward)."""
    p2 = json.loads((RES / "p2.json").read_text(encoding="utf-8"))
    mom = p2["moments"]
    target = float(mom["H_daily"])
    mp = modx_params()
    grid = {}
    for Hs in (0.03, 0.06, 0.09):
        cal = calibrate(mom, Hs)
        hs = [rep_stats(simulate_panel(cal, np.random.default_rng(500 + i), mp, mom))["H_daily_all"] for i in range(3)]
        grid[Hs] = (float(np.mean(hs)), cal)
        print("ii", Hs, grid[Hs][0], flush=True)
    xs = sorted(grid)
    ys = [grid[x][0] for x in xs]
    H_ii = float(np.clip(np.interp(target, ys, xs) if ys[0] < ys[-1] else xs[0], 0.01, 0.2))
    cal = calibrate(mom, H_ii)
    path = RES / "sim_ii_reps.jsonl"
    done = sum(1 for _ in open(path, encoding="utf-8")) if path.exists() else 0
    for r in range(done, reps):
        s_ = rep_stats(simulate_panel(cal, np.random.default_rng(3000 + r), mp, mom))
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(s_) + "\n")
    reps_ = [json.loads(l) for l in open(path, encoding="utf-8")]
    summ = {k: {"p95": float(np.nanpercentile([x[k] for x in reps_], 95)), "median": float(np.nanmedian([x[k] for x in reps_]))}
            for k in reps_[0]}
    out = {"H_ii": H_ii, "grid": {str(k): v[0] for k, v in grid.items()}, "calibration": cal, "reps": len(reps_), "summary": summ}
    (RES / "sim_ii.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    elif len(sys.argv) > 1 and sys.argv[1] == "ii":
        run_ii(int(sys.argv[2]) if len(sys.argv) > 2 else 50)
