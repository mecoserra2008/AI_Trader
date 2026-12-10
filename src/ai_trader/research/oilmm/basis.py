"""OILMM Part A: WTI CFD / CME reference vs Bybit CLUSDT (H-OILMM-1..4).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.oilmm.basis [--only m1,ticks,hist,stale]

Writes data/research/oilmm/partA.json. Every spread is a log ratio b = ln(A) - ln(B); dollar gaps (the user's TradingView
"USOIL - CLUSDT.P") are labelled as such.
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
DIR = ROOT / "data" / "research" / "oilmm"
XT = ROOT / "data" / "research" / "xt"
HIST = DIR / "hist"
TICKS = DIR / "ticks"
MIN = 60_000
SEG_CUT = pd.Timestamp("2026-07-01", tz="UTC")


# ---------------------------------------------------------------- generic statistics

def nw_se(x: np.ndarray, y: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on x (x includes the constant) with Newey-West SEs."""
    import statsmodels.api as sm

    r = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return np.asarray(r.params), np.asarray(r.bse)


def half_life(phi: float, se: float) -> dict:
    if not (0 < phi < 1):
        return {"phi": phi, "phi_se": se, "hl": float("inf"), "lo": float("nan"), "hi": float("inf")}
    hl = -math.log(2) / math.log(phi)
    d = math.log(2) / (phi * math.log(phi) ** 2)
    lo, hi = phi - 1.96 * se, phi + 1.96 * se
    hl_lo = -math.log(2) / math.log(lo) if 0 < lo < 1 else 0.0
    hl_hi = -math.log(2) / math.log(hi) if 0 < hi < 1 else float("inf")
    return {"phi": phi, "phi_se": se, "hl": hl, "hl_se_delta": d * se, "lo": hl_lo, "hi": hl_hi}


def ar1_half_life(b: pd.Series, seg: pd.Series, lags: int) -> dict:
    """Pooled AR(1) of a per-segment-demeaned series on consecutive observations of the same segment."""
    df = pd.DataFrame({"b": b.values, "seg": seg.values})
    df["b"] = df["b"] - df.groupby("seg")["b"].transform("mean")
    df["lag"] = df.groupby("seg")["b"].shift(1)
    df = df.dropna()
    x = np.column_stack([np.ones(len(df)), df["lag"].values])
    p, s = nw_se(x, df["b"].values, lags)
    out = half_life(float(p[1]), float(s[1]))
    out["n"] = int(len(df))
    return out


def adf_kpss(x: np.ndarray) -> dict:
    from statsmodels.tsa.stattools import adfuller, kpss

    a = adfuller(x, autolag="BIC", maxlag=30)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = kpss(x, regression="c", nlags="auto")
    return {"adf_stat": float(a[0]), "adf_p": float(a[1]), "adf_lags": int(a[2]), "kpss_stat": float(k[0]), "kpss_p": float(k[1]), "n": int(len(x))}


def qtiles(x, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    return {f"p{int(q * 100):02d}": float(np.quantile(x, q)) for q in qs} | {"mean": float(x.mean()), "sd": float(x.std()), "n": int(len(x))}


def session_block(ts_ms: np.ndarray) -> np.ndarray:
    h = pd.to_datetime(ts_ms, unit="ms", utc=True).hour
    return np.select([(h >= 23) | (h < 7), (h >= 7) & (h < 13), (h >= 13) & (h < 20), (h >= 20) & (h < 22)], ["asia", "europe", "us", "us_late"], "break")


# ---------------------------------------------------------------- 1. cTrader m1 window vs CLUSDT L1 ticks (H-OILMM-1)

@functools.lru_cache(maxsize=4)
def _l1_days(sym: str) -> pd.DataFrame:
    fs = sorted(glob.glob(str(XT / "bybit_hist" / "book" / sym / "*.parquet")))
    out = []
    for f in fs:
        d = pd.read_parquet(f, columns=["ts", "bid", "ask"])
        out.append(d[(d.bid > 0) & (d.ask > d.bid)])
    return pd.concat(out, ignore_index=True).sort_values("ts")


def _mid_at(book: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    ts = book["ts"].to_numpy()
    mid = (0.5 * (book["bid"] + book["ask"])).to_numpy()
    i = np.searchsorted(ts, t, side="right") - 1
    ok = i >= 0
    out = np.full(len(t), np.nan)
    out[ok] = mid[i[ok]]
    # stale guard: the last update must be within 60 s
    age = np.where(ok, t - ts[np.clip(i, 0, None)], np.inf)
    out[age > 60_000] = np.nan
    return out


def m1_frame(shift_ms: int = 0) -> pd.DataFrame:
    perp = _l1_days("CLUSDT")
    bz = _l1_days("BZUSDT")
    t0, t1 = int(perp.ts.min()), int(perp.ts.max())
    cfd = {}
    for n in ("WTI", "USOIL.F", "BRENT"):
        d = pd.read_parquet(XT / "ctrader_m1_BARS" / f"{n}.parquet")
        cfd[n] = d[(d.ts >= t0) & (d.ts < t1) & (d.ticks > 0)].set_index("ts")
    idx = cfd["WTI"].index
    end = idx.to_numpy() + MIN + shift_ms
    f = pd.DataFrame(index=idx)
    f["wti"] = cfd["WTI"]["close"]
    f["wti_ticks"] = cfd["WTI"]["ticks"]
    f["usoil_f"] = cfd["USOIL.F"]["close"].reindex(idx)
    f["brent"] = cfd["BRENT"]["close"].reindex(idx)
    f["perp"] = _mid_at(perp, end)
    f["bz"] = _mid_at(bz, end)
    f = f.dropna(subset=["wti", "perp"])
    f["b"] = np.log(f["wti"]) - np.log(f["perp"])
    f["b_usoil_f"] = np.log(f["usoil_f"]) - np.log(f["perp"])
    f["gap_usd"] = f["wti"] - f["perp"]
    f["gap_usd_f"] = f["usoil_f"] - f["perp"]
    # trading-session id: a CFD session starts 23:00 UTC; consecutive minutes only
    t = pd.to_datetime(f.index, unit="ms", utc=True)
    f["sess"] = (t + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
    f["block"] = session_block(f.index.to_numpy())
    f["consec"] = np.r_[False, np.diff(f.index.to_numpy()) == MIN]
    return f


def part_m1() -> dict:
    f = m1_frame()
    out: dict = {"window": [str(pd.to_datetime(f.index.min(), unit="ms", utc=True)), str(pd.to_datetime(f.index.max(), unit="ms", utc=True))], "minutes": int(len(f))}
    # clock offset / effective lag: perp sampled at minute end + delta; correlation of 1 m returns with the CFD's
    best = []
    for dms in range(-40_000, 40_001, 5_000):
        g = m1_frame(dms) if dms else f
        r_c = np.log(g["wti"]).diff()
        r_p = np.log(g["perp"]).diff()
        ok = g["consec"] & r_c.notna() & r_p.notna()
        best.append((dms, float(np.corrcoef(r_c[ok], r_p[ok])[0, 1])))
    out["sampling_shift_corr"] = best
    out["sampling_shift_best_ms"] = max(best, key=lambda x: x[1])[0]
    # levels by session block
    out["levels"] = {}
    for blk, g in f.groupby("block"):
        out["levels"][blk] = {"b_bp": qtiles(1e4 * g["b"]), "gap_usd": qtiles(g["gap_usd"]), "gap_usd_usoil_f": qtiles(g["gap_usd_f"]),
                              "dev_bp": qtiles(1e4 * (g["b"] - f.loc[g.index].groupby("sess")["b"].transform("median")))}
    out["levels"]["all"] = {"b_bp": qtiles(1e4 * f["b"]), "gap_usd": qtiles(f["gap_usd"]), "gap_usd_usoil_f": qtiles(f["gap_usd_f"]),
                            "dev_bp": qtiles(1e4 * (f["b"] - f.groupby("sess")["b"].transform("median")))}
    out["daily_median_b_bp"] = {k: float(1e4 * v) for k, v in f.groupby("sess")["b"].median().items()}
    out["daily_median_gap_usd"] = {k: float(v) for k, v in f.groupby("sess")["gap_usd"].median().items()}
    # H-OILMM-1: half-life on consecutive open minutes, session-demeaned
    c = f[f["consec"] | f["consec"].shift(-1, fill_value=False)]
    seg = (~c["consec"]).cumsum().astype(str) + "_" + c["sess"]
    out["h1_ar1"] = ar1_half_life(c["b"], c["sess"], 30)
    out["h1_ar1_runs"] = ar1_half_life(c["b"], seg, 30)
    dm = (f["b"] - f.groupby("sess")["b"].transform("mean")).to_numpy()
    out["h1_adf_kpss"] = adf_kpss(dm)
    out["h1_ar1_usoil_f"] = ar1_half_life(c["b_usoil_f"].dropna(), c.loc[c["b_usoil_f"].notna(), "sess"], 30)
    # 1 m lead-lag (descriptive)
    r_c = np.log(f["wti"]).diff()
    r_p = np.log(f["perp"]).diff()
    ok = f["consec"] & f["consec"].shift(1, fill_value=False)
    d = pd.DataFrame({"rp": r_p, "rc": r_c, "rc1": r_c.shift(1), "rp1": r_p.shift(1)})[ok].dropna()
    x = np.column_stack([np.ones(len(d)), d["rc"], d["rc1"], d["rp1"]])
    p, s = nw_se(x, d["rp"].to_numpy(), 10)
    out["leadlag_1m_perp_on_cfd"] = {"coef": dict(zip(["c", "rc_t", "rc_t-1", "rp_t-1"], p.tolist())), "t": dict(zip(["c", "rc_t", "rc_t-1", "rp_t-1"], (p / s).tolist())), "n": int(len(d))}
    x2 = np.column_stack([np.ones(len(d)), d["rp"], d["rp1"], d["rc1"]])
    y2 = d["rc"].to_numpy()
    p2, s2 = nw_se(x2, y2, 10)
    out["leadlag_1m_cfd_on_perp"] = {"coef": dict(zip(["c", "rp_t", "rp_t-1", "rc_t-1"], p2.tolist())), "t": dict(zip(["c", "rp_t", "rp_t-1", "rc_t-1"], (p2 / s2).tolist())), "n": int(len(d))}
    out["xcorr_1m"] = {str(k): float(d["rp"].corr(pd.Series(r_c.shift(k)[d.index]))) for k in (-2, -1, 0, 1, 2)}
    f.reset_index().to_parquet(DIR / "m1_frame.parquet")
    return out


# ---------------------------------------------------------------- 2. forward ticks (H-OILMM-2, -3)

def load_ticks(stream: str, sym: str = "CLUSDT") -> pd.DataFrame:
    fs = sorted(glob.glob(str(TICKS / "date=*" / f"{stream}_{sym}_*.csv")))
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def clock_offset(idx: pd.DataFrame) -> dict:
    """theta = Bybit clock - local clock from the REST round trips (server stamp vs send / receive)."""
    th = idx["server_ms"] - 0.5 * (idx["send_ms"] + idx["recv_ms"])
    rtt = idx["recv_ms"] - idx["send_ms"]
    good = rtt <= rtt.quantile(0.2)
    return {"theta_ms": float(th[good].median()), "theta_iqr_ms": float(th[good].quantile(0.75) - th[good].quantile(0.25)), "rtt_median_ms": float(rtt.median()), "rtt_p10_ms": float(rtt.quantile(0.1))}


def nymex_open(ts_ms: np.ndarray) -> np.ndarray:
    """CME Globex CL hours in winter (EST): Sun 23:00 -> Fri 22:00 UTC with a 22:00-23:00 UTC break."""
    t = pd.to_datetime(ts_ms, unit="ms", utc=True)
    wd, h = t.day_of_week, t.hour
    closed = (h == 22) | (wd == 5) | ((wd == 4) & (h >= 22)) | ((wd == 6) & (h < 23))
    return ~np.asarray(closed)


def hy_xcorr(t_a: np.ndarray, p_a: np.ndarray, t_b: np.ndarray, p_b: np.ndarray, lags_ms: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Hayashi-Yoshida cross-correlation of log prices a (reference) and b at lags: a's interval (A, B] is matched with
    b over (A + lag, B + lag]. A peak at lag > 0 = a leads b by lag. `keep` masks a's intervals (by end index)."""
    r = np.diff(p_a)
    A, B = t_a[:-1], t_a[1:]
    m = np.ones(len(r), bool) if keep is None else keep[1:]
    r, A, B = r[m], A[m], B[m]
    sb = np.diff(p_b)
    den = math.sqrt(float(np.sum(r**2)) * float(np.sum(sb**2)))
    out = []
    n = len(t_b)
    for lag in lags_ms:
        hi = np.clip(np.searchsorted(t_b, B + lag, side="left"), 0, n - 1)
        lo = np.clip(np.searchsorted(t_b, A + lag, side="right") - 1, 0, n - 1)
        out.append(float(np.sum(r * (p_b[hi] - p_b[lo]))) / den)
    return np.array(out)


def info_share(y: np.ndarray) -> dict:
    """Hasbrouck information share bounds of column 0 in a bivariate cointegrated system (1 s log prices)."""
    from statsmodels.tsa.vector_ar.vecm import VECM, select_order

    k = select_order(y, maxlags=10, deterministic="ci").bic
    k = int(max(1, min(10, k)))
    res = VECM(y, k_ar_diff=k, coint_rank=1, deterministic="ci").fit()
    a, b = res.alpha, res.beta
    a_perp = np.array([[-a[1, 0]], [a[0, 0]]])
    b_perp = np.array([[-b[1, 0]], [b[0, 0]]])
    gam = np.eye(2) - sum(res.gamma[:, 2 * i:2 * i + 2] for i in range(k))
    xi = b_perp @ np.linalg.inv(a_perp.T @ gam @ b_perp) @ a_perp.T
    psi = xi[0]
    om = res.sigma_u
    tot = float(psi @ om @ psi)
    f1 = np.linalg.cholesky(om)
    is1 = float((psi @ f1)[0] ** 2 / tot)
    p = np.array([[0, 1], [1, 0]])
    f2 = p @ np.linalg.cholesky(p @ om @ p) @ p
    is2 = float((psi @ f2)[0] ** 2 / tot)
    lo, hi = min(is1, is2), max(is1, is2)
    # component share (Gonzalo-Granger) for reference
    cs = a_perp[:, 0] / a_perp[:, 0].sum()
    return {"is_ref_lo": lo, "is_ref_hi": hi, "is_ref_mid": 0.5 * (lo + hi), "cs_ref": float(cs[0]), "k_ar_diff": k, "alpha": a[:, 0].tolist(), "beta": b[:, 0].tolist(), "n": int(len(y))}


def one_leg_rule(ref_t: np.ndarray, ref_p: np.ndarray, perp_known_t: np.ndarray, perp_mid: np.ndarray, book_t: np.ndarray, bid: np.ndarray, ask: np.ndarray,
                 grid: np.ndarray, k_bp: float, h_ms: int, lat_ms: int = 150, fee_bp: float = 2.75) -> dict:
    """H-OILMM-3 taker rule. ref_t / perp_known_t = times the values were KNOWN (Bybit clock); book_t = matching-engine
    times for execution. Entry at the touch lat_ms after the signal, exit at the opposite touch h_ms later."""
    def at(tt, t, v):
        i = np.searchsorted(tt, t, side="right") - 1
        return np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)

    g_ref = np.log(at(ref_t, grid, ref_p)) - np.log(at(ref_t, grid - 1000, ref_p))
    g_perp = np.log(at(perp_known_t, grid, perp_mid)) - np.log(at(perp_known_t, grid - 1000, perp_mid))
    gap = 1e4 * (g_ref - g_perp)
    trades = []
    busy_until = -1
    for j in np.flatnonzero(np.abs(gap) > k_bp):
        t = grid[j]
        if t < busy_until or not np.isfinite(gap[j]):
            continue
        s = 1.0 if gap[j] > 0 else -1.0
        te, tx = t + lat_ms, t + lat_ms + h_ms
        ie = np.searchsorted(book_t, te, side="right") - 1
        ix = np.searchsorted(book_t, tx, side="right") - 1
        if ie < 0 or ix < 0 or tx > book_t[-1]:
            continue
        pe = ask[ie] if s > 0 else bid[ie]
        px = bid[ix] if s > 0 else ask[ix]
        gross = s * 1e4 * math.log(px / pe)
        trades.append((t, s, gross, gross - 2 * fee_bp))
        busy_until = tx
    if not trades:
        return {"n": 0}
    tr = np.array(trades)
    net = tr[:, 3]
    if len(net) >= 3:
        x = np.ones((len(net), 1))
        p, se = nw_se(x, net, 5)
        t_stat = float(p[0] / se[0]) if se[0] > 0 else float("nan")
    else:
        t_stat = float("nan")
    return {"n": int(len(net)), "mean_gross_bp": float(tr[:, 2].mean()), "mean_net_bp": float(net.mean()), "t_net": t_stat, "hit": float((net > 0).mean()), "sum_net_bp": float(net.sum())}


def part_ticks() -> dict:
    idx = load_ticks("index")
    book = load_ticks("book")
    if idx.empty or book.empty:
        return {"error": "no ticks recorded"}
    off = clock_offset(idx)
    th = off["theta_ms"]
    out: dict = {"clock": off}
    # reference: Pyth front-month WTI as carried by the CLUSDT index, stamped by the index update time (Bybit clock)
    ref = idx.dropna(subset=["pyth_f"]).sort_values("update_ms").drop_duplicates("update_ms")
    ref = ref[ref["pyth_f"] > 0]
    book = book[(book.bid > 0) & (book.ask > book.bid)].sort_values("cts").drop_duplicates("cts", keep="last")
    book["mid"] = 0.5 * (book.bid + book.ask)
    t_lo = max(ref.update_ms.min(), book.cts.min())
    t_hi = min(ref.update_ms.max(), book.cts.max())
    out["window_utc"] = [str(pd.to_datetime(t_lo, unit="ms", utc=True)), str(pd.to_datetime(t_hi, unit="ms", utc=True))]
    out["rows"] = {"index_polls": int(len(idx)), "ref_updates": int(len(ref)), "book_updates": int(len(book)), "ref_changes": int((ref.pyth_f.diff() != 0).sum())}
    out["ref_update_interval_ms"] = qtiles(np.diff(ref.update_ms.to_numpy()))
    # staleness of the CME legs through the NYMEX break (22:00-23:00 UTC): share of polls where pyth_f changed
    ref_open = nymex_open(ref.update_ms.to_numpy())
    chg = ref.pyth_f.diff().fillna(0).to_numpy() != 0
    out["pyth_change_share"] = {"open": float(chg[ref_open].mean()) if ref_open.any() else None, "closed": float(chg[~ref_open].mean()) if (~ref_open).any() else None,
                                "closed_polls": int((~ref_open).sum())}
    hl_chg = idx.sort_values("update_ms")["hl"].diff().fillna(0).to_numpy() != 0
    io = nymex_open(idx.sort_values("update_ms").update_ms.to_numpy())
    out["hl_change_share"] = {"open": float(hl_chg[io].mean()) if io.any() else None, "closed": float(hl_chg[~io].mean()) if (~io).any() else None}
    # basis reference vs perp at 1 s (Bybit clock), open hours only
    grid = np.arange(int(t_lo) // 1000 * 1000 + 1000, int(t_hi), 1000)
    grid = grid[nymex_open(grid)]
    def at(tt, t, v):
        i = np.searchsorted(tt, t, side="right") - 1
        return np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)
    pr = at(ref.update_ms.to_numpy(), grid, ref.pyth_f.to_numpy())
    pg = at(ref.update_ms.to_numpy(), grid, ref.pyth_g.to_numpy())
    ix = at(ref.update_ms.to_numpy(), grid, ref["index"].to_numpy())
    pm = at(book.cts.to_numpy(), grid, book.mid.to_numpy())
    b = np.log(pr) - np.log(pm)
    out["basis_1s"] = {"front_minus_perp_bp": qtiles(1e4 * b), "front_minus_perp_usd": qtiles(pr - pm), "index_minus_perp_bp": qtiles(1e4 * (np.log(ix) - np.log(pm))),
                       "front_minus_next_usd": qtiles(pr - pg)}
    seg = pd.Series((np.r_[False, np.diff(grid) == 1000] == False).cumsum())  # noqa: E712
    ok = np.isfinite(b)
    if ok.sum() > 600:
        out["basis_1s_ar1"] = ar1_half_life(pd.Series(b[ok]), seg[ok], 60)
        # 1 m sampling of the same
        g60 = grid[ok][::60]
        b60 = b[ok][::60]
        seg60 = pd.Series((np.r_[False, np.diff(g60) == 60_000] == False).cumsum())  # noqa: E712
        if len(b60) > 60:
            out["basis_1m_ar1_ref"] = ar1_half_life(pd.Series(b60), seg60, 10)
    # H-OILMM-2: HY lead-lag on ticks (open hours), lags -5..+5 s step 100 ms
    rt, rp = ref.update_ms.to_numpy(), np.log(ref.pyth_f.to_numpy())
    keep = ref_open
    chg_mask = np.r_[True, np.diff(rp) != 0]
    rt_c, rp_c, keep_c = rt[chg_mask], rp[chg_mask], keep[chg_mask]
    bt, bp = book.cts.to_numpy(), np.log(book.mid.to_numpy())
    bchg = np.r_[True, np.diff(bp) != 0]
    bt_c, bp_c = bt[bchg], bp[bchg]
    lags = np.arange(-5000, 5001, 100)
    hy = hy_xcorr(rt_c, rp_c, bt_c, bp_c, lags, keep_c)
    j = int(np.argmax(np.abs(hy)))
    out["hy"] = {"lags_ms": lags.tolist(), "corr": hy.tolist(), "argmax_lag_ms": int(lags[j]), "max_corr": float(hy[j]), "corr_at_0": float(hy[lags.tolist().index(0)])}
    # the same with the index itself as the reference (what the perp is anchored to)
    it, ip = ref.update_ms.to_numpy(), np.log(ref["index"].to_numpy())
    ic = np.r_[True, np.diff(ip) != 0]
    hy_i = hy_xcorr(it[ic], ip[ic], bt_c, bp_c, lags, ref_open[ic])
    ji = int(np.argmax(np.abs(hy_i)))
    out["hy_index"] = {"argmax_lag_ms": int(lags[ji]), "max_corr": float(hy_i[ji]), "corr": hy_i.tolist()}
    # information share at 1 s, open hours, longest contiguous stretch(es)
    y = np.column_stack([np.log(pr), np.log(pm)])
    good = np.isfinite(y).all(axis=1)
    y = y[good]
    hours_open = float(good.sum() / 3600)
    out["open_hours_jointly"] = hours_open
    if len(y) > 3600:
        try:
            out["is_1s"] = info_share(y)
        except Exception as e:  # noqa: BLE001
            out["is_1s"] = {"error": repr(e)}
        try:
            yi = np.column_stack([np.log(ix), np.log(pm)])[good]
            out["is_1s_index"] = info_share(yi)
        except Exception as e:  # noqa: BLE001
            out["is_1s_index"] = {"error": repr(e)}
    # H-OILMM-3: one-leg taker rule; values are KNOWN at local receive + theta (Bybit clock)
    ref_known = (ref.recv_ms + th).to_numpy()
    o = np.argsort(ref_known)
    book_known = (book.recv_ms + th).to_numpy()
    ob = np.argsort(book_known)
    g100 = np.arange(int(t_lo) // 100 * 100 + 2000, int(t_hi) - 60_000, 100)
    g100 = g100[nymex_open(g100)]
    rule = {}
    for kb in (2.0, 4.0, 6.0, 8.0):
        for h in (1000, 5000, 30_000):
            rule[f"k{kb:g}_h{h // 1000}s"] = one_leg_rule(ref_known[o], ref.pyth_f.to_numpy()[o], book_known[ob], book.mid.to_numpy()[ob], bt, book.bid.to_numpy(), book.ask.to_numpy(), g100, kb, h)
    out["one_leg"] = rule
    out["one_leg_registered"] = rule["k4_h5s"]
    out["one_leg_registered_fee5p5"] = one_leg_rule(ref_known[o], ref.pyth_f.to_numpy()[o], book_known[ob], book.mid.to_numpy()[ob], bt, book.bid.to_numpy(), book.ask.to_numpy(), g100, 4.0, 5000, fee_bp=5.5)
    # oracle (no latency: decide on the Bybit-clock stamps) = upper bound of a co-located taker
    out["one_leg_oracle_k4_h5s"] = one_leg_rule(rt, ref.pyth_f.to_numpy(), bt, book.mid.to_numpy(), bt, book.bid.to_numpy(), book.ask.to_numpy(), g100, 4.0, 5000, lat_ms=0)
    out["perp_spread_bp"] = qtiles(1e4 * (book.ask - book.bid) / book.mid)
    return out


# ---------------------------------------------------------------- 3. long history (H-OILMM-4)

def part_hist() -> dict:
    from ai_trader.research.sprgb.core import front_months

    cl = pd.read_parquet(HIST / "CLF_1h.parquet").drop_duplicates("ts").set_index("ts").sort_index()
    p = pd.read_parquet(HIST / "CLUSDT_1h_last.parquet").set_index("ts").sort_index()
    pi = pd.read_parquet(HIST / "CLUSDT_1h_index.parquet").set_index("ts").sort_index()
    f = pd.DataFrame(index=p.index)
    f["perp"] = p["close"]
    f["perp_idx"] = pi["close"].reindex(f.index)
    f["cl_open_bar"] = f.index.isin(cl.index)
    f["cl"] = cl["close"].reindex(f.index).ffill()
    f = f.dropna(subset=["cl"])
    t = pd.to_datetime(f.index, unit="ms", utc=True)
    f["gap_usd"] = f["cl"] - f["perp"]
    f["b"] = np.log(f["cl"]) - np.log(f["perp"])
    fm = front_months(pd.DatetimeIndex(t.tz_localize(None).normalize()))
    roll = pd.Series(fm["cl"].to_numpy(), index=f.index).diff().fillna(0).ne(0)
    day = pd.Series(t.normalize(), index=f.index)
    roll_days = set(day[roll])
    # roll window: the front-change day +- 1 calendar day (yfinance rolls are fuzzy by a day)
    win = set()
    for d in roll_days:
        for k in (-1, 0, 1):
            win.add(d + pd.Timedelta(days=k))
    f["roll_win"] = day.isin(win).to_numpy()
    f["closed"] = ~f["cl_open_bar"]
    med = f["gap_usd"].rolling(120, min_periods=48).median().shift(1)
    mad = (f["gap_usd"] - med).abs().rolling(120, min_periods=48).median().shift(1) * 1.4826
    f["large"] = (f["gap_usd"] - med).abs() > 3 * mad
    f["seg"] = np.where(t < SEG_CUT, "llm_in_sample", "clean_holdout")
    from scipy.stats import binomtest

    out: dict = {"window": [str(t.min()), str(t.max())], "hours": int(len(f))}
    for s, g in f.groupby("seg"):
        g = g.dropna(subset=["large"])
        lg = g[g["large"]]
        art = (lg["closed"] | lg["roll_win"]).sum()
        base = float((g["closed"] | g["roll_win"]).mean())
        bt = binomtest(int(art), int(len(lg)), base, alternative="greater") if len(lg) else None
        out[s] = {"hours": int(len(g)), "large_hours": int(len(lg)), "large_share_closed_or_roll": float(art / max(1, len(lg))), "base_share_closed_or_roll": base,
                  "large_share_closed": float(lg["closed"].mean()) if len(lg) else None, "large_share_roll": float(lg["roll_win"].mean()) if len(lg) else None,
                  "binom_p": float(bt.pvalue) if bt else None, "gap_usd": qtiles(g["gap_usd"]), "gap_usd_open_hours": qtiles(g.loc[~g["closed"], "gap_usd"]),
                  "gap_usd_closed_hours": qtiles(g.loc[g["closed"], "gap_usd"])}
    # largest gaps with a cause class
    top = f.reindex(f["gap_usd"].abs().sort_values(ascending=False).index).head(40)
    rows, seen = [], []
    for ts, r in top.iterrows():
        if any(abs(ts - s) < 24 * 3600_000 for s in seen):
            continue
        seen.append(ts)
        tt = pd.to_datetime(ts, unit="ms", utc=True)
        cause = []
        if ts < p.index.min() + 7 * 24 * 3600_000:
            cause.append("listing week")
        if r["closed"]:
            cause.append("NYMEX closed (CL=F carried forward)")
        if r["roll_win"]:
            cause.append("CL roll window")
        rows.append({"utc": str(tt), "cl": float(r["cl"]), "perp": float(r["perp"]), "perp_index": float(r["perp_idx"]) if pd.notna(r["perp_idx"]) else None,
                     "gap_usd": float(r["gap_usd"]), "gap_log_bp": float(1e4 * r["b"]), "cause": ", ".join(cause) or "open market"})
        if len(rows) >= 10:
            break
    out["top_gaps"] = rows
    out["gap_usd_all"] = qtiles(f["gap_usd"])
    out["share_hours_gap_gt_3usd"] = float((f["gap_usd"].abs() > 3).mean())
    # weekends: CL Friday close -> reopen, CLUSDT across the close
    clt = cl.index.to_numpy()
    gaps = np.flatnonzero(np.diff(clt) > 24 * 3600_000)
    wk = []
    pts = p.index.to_numpy()
    pcl = p["close"].to_numpy()
    popen = p["open"].to_numpy()

    def perp_at(tms: int) -> float:
        i = np.searchsorted(pts, tms - 3600_000, side="right") - 1  # the bar ending at tms closes at tms
        return float(pcl[i]) if i >= 0 and pts[i] == tms - 3600_000 else float("nan")

    for gi in gaps:
        t_close = int(clt[gi]) + 3600_000
        t_open = int(clt[gi + 1])
        if t_close < pts.min() + 3600_000:
            continue
        c_fri = float(cl["close"].iloc[gi])
        c_open = float(cl["open"].iloc[gi + 1])
        p_fri, p_open, p_2h = perp_at(t_close), perp_at(t_open), perp_at(t_open + 2 * 3600_000)
        if not all(np.isfinite([p_fri, p_open, p_2h])):
            continue
        dts = pd.to_datetime(t_open, unit="ms", utc=True)
        roll_cross = any(pd.to_datetime(t_close, unit="ms", utc=True).normalize() <= d <= dts.normalize() for d in roll_days)
        wk.append({"reopen_utc": str(dts), "hours_closed": (t_open - t_close) / 3600_000, "w_perp": math.log(p_open / p_fri), "gap_cl": math.log(c_open / c_fri),
                   "rev_2h": math.log(p_2h / p_open), "basis_fri": math.log(c_fri / p_fri), "roll": bool(roll_cross), "seg": "llm_in_sample" if dts < SEG_CUT else "clean_holdout"})
    w = pd.DataFrame(wk)
    import statsmodels.api as sm

    def ols(y, x):
        if len(y) < 5:
            return {"n": int(len(y))}
        r = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC3")
        return {"slope": float(r.params.iloc[1]), "t": float(r.tvalues.iloc[1]), "p": float(r.pvalues.iloc[1]), "r2": float(r.rsquared), "n": int(len(y))}

    out["weekends"] = {}
    for s, g in w.groupby("seg"):
        g2 = g[~g["roll"] & (g["hours_closed"] > 40)]
        out["weekends"][s] = {"gap_on_w": ols(g2["gap_cl"], g2["w_perp"]), "rev_on_w": ols(g2["rev_2h"], g2["w_perp"]),
                              "gap_minus_w_bp": qtiles(1e4 * (g2["gap_cl"] - g2["w_perp"])), "n_weekends": int(len(g2))}
    daily = w[(w["hours_closed"] < 3)]
    out["daily_breaks"] = {"n": int(len(daily)), "gap_on_w": ols(daily["gap_cl"], daily["w_perp"]) if len(daily) else {}}
    w.to_csv(DIR / "weekends.csv", index=False)
    f.reset_index().to_parquet(DIR / "h1_frame.parquet")
    return out


# ---------------------------------------------------------------- 4. stale index and funding (descriptive)

def part_stale() -> dict:
    ix = pd.read_parquet(HIST / "CLUSDT_1m_index.parquet").set_index("ts").sort_index()
    la = pd.read_parquet(HIST / "CLUSDT_1m_last.parquet").set_index("ts").sort_index()
    f = pd.DataFrame({"idx": ix["close"], "last": la["close"]}).dropna()
    t = f.index.to_numpy()
    f["open"] = nymex_open(t)
    tt = pd.to_datetime(t, unit="ms", utc=True)
    weekend = np.asarray((tt.day_of_week == 5) | ((tt.day_of_week == 4) & (tt.hour >= 22)) | ((tt.day_of_week == 6) & (tt.hour < 23)))
    f["kind"] = np.where(f["open"], "nymex_open", np.where(weekend, "weekend", "daily_break"))
    f["d_idx"] = np.log(f["idx"]).diff()
    f["d_last"] = np.log(f["last"]).diff()
    f["prem_bp"] = 1e4 * (np.log(f["last"]) - np.log(f["idx"]))
    out = {}
    for k, g in f.groupby("kind"):
        out[k] = {"minutes": int(len(g)), "idx_zero_change_share": float((g["d_idx"].abs() < 1e-12).mean()), "idx_abs_ret_bp_mean": float(1e4 * g["d_idx"].abs().mean()),
                  "last_abs_ret_bp_mean": float(1e4 * g["d_last"].abs().mean()), "premium_bp": qtiles(g["prem_bp"])}
    fu = pd.read_parquet(HIST / "CLUSDT_funding.parquet")
    fu["dt"] = pd.to_datetime(fu.ts, unit="ms", utc=True)
    last30 = fu[fu.dt >= fu.dt.max() - pd.Timedelta(days=30)]
    last90 = fu[fu.dt >= fu.dt.max() - pd.Timedelta(days=90)]
    out["funding"] = {"last_rate": float(fu.rate.iloc[-1]), "sum_30d_pct": float(100 * last30.rate.sum()), "sum_90d_pct": float(100 * last90.rate.sum()),
                      "short_pays_share_30d": float((last30.rate < 0).mean()), "per_day_30d_bp": float(1e4 * last30.rate.sum() / 30), "n_30d": int(len(last30)),
                      "monthly_sum_pct": {str(k): float(100 * v) for k, v in fu.groupby(fu.dt.dt.strftime("%Y-%m"))["rate"].sum().items()}}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="m1,ticks,hist,stale")
    a = ap.parse_args(argv)
    p = DIR / "partA.json"
    res = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for part in a.only.split(","):
        fn = {"m1": part_m1, "ticks": part_ticks, "hist": part_hist, "stale": part_stale}[part]
        res[part] = fn()
        p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print(part, "done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
