"""MRA-SIG-2 family: are the desk's square-root-of-time daily sigmas biased against realised next-24h variance?

Objects (all from the live code paths, recomputed on lake bars as of READ_AS_OF; research.frame.market_frame, funding/OI off):
  y_rb    = RV24 / (24 sigma_1h^2), sigma_1h = sigma_risk_next of the 1h frame (robust_bc; tools.market_state robust_sigma_day
            and execution/gate.py:503 risk_daily are sqrt(24) x this)                                       -> MRA-SIG-2
  y_card  = RV24 / (24 sd168^2), sd168 = sample sd (ddof 1) of the last 168 1h log returns (desk/challenge.py:317-323,
            :892, :947)                                                                                      -> MRA-SIG-2-CARD
  y_s6    = RV24 / (6 sigma_4h^2) at 4h closes (the sqrt(6) arm; reported only)
  QLIKE   of 24 sigma_1h^2 vs the native 1d robust_bc sigma_1d^2 at 00:00 UTC origins                       -> MRA-SIG-2-QL
  hour-of-day profile of ln mean y_rb                                                                       -> MRA-SIG-2-HOD
RV24 at origin t = sum of the next 24 squared 1h log returns (bars closing t+1h .. t+24h, no gap).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.modelrisk import common as C

WARM = {"1h": 1000, "4h": 500, "1d": 120}
BLOCK_DAYS = 5
NW_LAG_DAYS = 5
BAR = 0.10          # materiality (log points)
NULL_EDGE = 0.05    # tested edge (log points)


# ============================================================================ panel construction
def origins_1h(f: pl.DataFrame, warm: int = WARM["1h"]) -> pl.DataFrame:
    """Per 1h close t of one symbol: y_rb, y_card, rv24, sigma_1h, sd168. f: market_frame 1h (close_ts, ret, sigma_risk_next)."""
    f = f.sort("close_ts")
    ts = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    r = f["ret"].to_numpy().astype(float)
    s = f["sigma_risk_next"].to_numpy().astype(float)
    n = len(ts)
    r2 = np.where(np.isfinite(r), r * r, np.nan)
    cs = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(r2, nan=0.0))])
    nn = np.concatenate([[0], np.cumsum(np.isfinite(r2).astype(int))])
    rv = np.full(n, np.nan)
    if n > 24:
        j = np.arange(n - 24)
        ok = (ts[j + 24] - ts[j] == 24 * C.H1) & (nn[j + 25] - nn[j + 1] == 24)
        rv[j[ok]] = (cs[j + 25] - cs[j + 1])[ok]
    # sd168: the card's sample sd of the last 168 returns (rows, as the card: no gap rule), ddof 1
    rr = np.nan_to_num(r, nan=0.0)
    c1 = np.concatenate([[0.0], np.cumsum(rr)])
    c2 = np.concatenate([[0.0], np.cumsum(rr * rr)])
    sd = np.full(n, np.nan)
    if n > 168:
        j = np.arange(168, n)
        m1 = (c1[j + 1] - c1[j - 167]) / 168.0
        m2 = (c2[j + 1] - c2[j - 167]) / 168.0
        var = (m2 - m1 * m1) * 168.0 / 167.0
        sd[j] = np.sqrt(np.maximum(var, 0.0))
    keep = np.zeros(n, bool)
    keep[warm:] = True
    df = pl.DataFrame({"ts": ts, "sigma_1h": s, "sd168": sd, "rv24": rv}).filter(pl.Series(keep))
    df = df.with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("t"))
    df = df.filter(pl.col("rv24").is_not_nan() & pl.col("sigma_1h").is_not_nan() & (pl.col("sigma_1h") > 0))
    return df.with_columns(
        (pl.col("rv24") / (24.0 * pl.col("sigma_1h") ** 2)).alias("y_rb"),
        pl.when(pl.col("sd168") > 0).then(pl.col("rv24") / (24.0 * pl.col("sd168") ** 2)).otherwise(None).alias("y_card"),
        pl.col("t").dt.hour().alias("hour"),
    )


def origins_4h(f4: pl.DataFrame, o1: pl.DataFrame, warm: int = WARM["4h"]) -> pl.DataFrame:
    """Per 4h close: y_s6 = RV24 / (6 sigma_4h^2); RV24 from the 1h panel at the same close time."""
    f4 = f4.sort("close_ts").with_row_index("i").filter(pl.col("i") >= warm)
    a = f4.select(pl.col("close_ts").dt.epoch("ms").alias("ts"), pl.col("sigma_risk_next").alias("sigma_4h"))
    j = a.join(o1.select("ts", "t", "rv24"), on="ts", how="inner").filter(pl.col("sigma_4h").is_not_nan() & (pl.col("sigma_4h") > 0))
    return j.with_columns((pl.col("rv24") / (6.0 * pl.col("sigma_4h") ** 2)).alias("y_s6"))


def origins_1d(fd: pl.DataFrame, o1: pl.DataFrame, warm: int = WARM["1d"]) -> pl.DataFrame:
    """Per 1d close (00:00 UTC): native sigma_1d^2 vs 24 sigma_1h^2, RV24; QLIKE of both (RV24 > 0 only)."""
    fd = fd.sort("close_ts").with_row_index("i").filter(pl.col("i") >= warm)
    a = fd.select(pl.col("close_ts").dt.epoch("ms").alias("ts"), pl.col("sigma_risk_next").alias("sigma_1d"))
    j = a.join(o1.select("ts", "t", "rv24", "sigma_1h"), on="ts", how="inner")
    j = j.filter(pl.col("sigma_1d").is_not_nan() & (pl.col("sigma_1d") > 0) & (pl.col("rv24") > 0))
    fa = 24.0 * pl.col("sigma_1h") ** 2
    fb = pl.col("sigma_1d") ** 2
    return j.with_columns(
        (pl.col("rv24") / fa - (pl.col("rv24") / fa).log() - 1.0).alias("ql_a"),
        (pl.col("rv24") / fb - (pl.col("rv24") / fb).log() - 1.0).alias("ql_b"),
    ).with_columns((pl.col("ql_a") - pl.col("ql_b")).alias("dql"))


def build_panel(symbols=None, as_of: datetime | None = None) -> dict[str, pl.DataFrame]:
    """All three origin panels for universe L (one symbol at a time; frames dropped after use)."""
    from ai_trader.research.frame import market_frame

    as_of = as_of or C.READ_AS_OF
    p1, p4, pd_ = [], [], []
    for sym in symbols or C.UNIVERSE_L:
        f1 = market_frame(sym, "1h", as_of, funding=False, oi=False).select("close_ts", "ret", "sigma_risk_next")
        o1 = origins_1h(f1)
        del f1
        f4 = market_frame(sym, "4h", as_of, funding=False, oi=False).select("close_ts", "sigma_risk_next")
        o4 = origins_4h(f4, o1)
        del f4
        fd = market_frame(sym, "1d", as_of, funding=False, oi=False).select("close_ts", "sigma_risk_next")
        od = origins_1d(fd, o1)
        del fd
        lit = pl.lit(sym).alias("symbol")
        p1.append(o1.with_columns(lit).select("symbol", "ts", "t", "hour", "sigma_1h", "sd168", "rv24", "y_rb", "y_card"))
        p4.append(o4.with_columns(lit).select("symbol", "ts", "t", "sigma_4h", "rv24", "y_s6"))
        pd_.append(od.with_columns(lit).select("symbol", "ts", "t", "sigma_1h", "sigma_1d", "rv24", "ql_a", "ql_b", "dql"))
        C.log(f"{sym}: 1h {o1.height} 4h {o4.height} 1d {od.height}")
    end = as_of - timedelta(hours=24)
    f = lambda L: pl.concat(L).filter(pl.col("t") <= end)  # noqa: E731
    return {"p1": f(p1), "p4": f(p4), "pd": f(pd_)}


def segment(df: pl.DataFrame, seg: str) -> pl.DataFrame:
    if seg == "IS":
        return df.filter((pl.col("t") >= C.IS_START) & (pl.col("t") < C.CUT))
    return df.filter(pl.col("t") >= C.CUT)


# ============================================================================ the pooled log-mean ratio and its inference
def cells(df: pl.DataFrame, col: str, by_hour: bool = False):
    """Sum and count of `col` per (day, symbol[, hour]) as dense arrays over the segment's days and symbols."""
    d = df.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan()).with_columns(pl.col("t").dt.date().alias("day"))
    days = sorted(d["day"].unique().to_list())
    syms = sorted(d["symbol"].unique().to_list())
    di = {x: i for i, x in enumerate(days)}
    si = {x: i for i, x in enumerate(syms)}
    keys = ["day", "symbol"] + (["hour"] if by_hour else [])
    g = d.group_by(keys).agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
    shape = (len(days), len(syms)) + ((24,) if by_hour else ())
    S, N = np.zeros(shape), np.zeros(shape)
    ii = np.array([di[x] for x in g["day"].to_list()], int)
    jj = np.array([si[x] for x in g["symbol"].to_list()], int)
    if by_hour:
        hh = g["hour"].to_numpy().astype(int)
        S[ii, jj, hh] = g["s"].to_numpy()
        N[ii, jj, hh] = g["n"].to_numpy()
    else:
        S[ii, jj] = g["s"].to_numpy()
        N[ii, jj] = g["n"].to_numpy()
    return S, N, days, syms


def boot_logmean(S: np.ndarray, N: np.ndarray, n_boot: int = C.B_BOOT, seed: int = C.SEED, block: int = BLOCK_DAYS) -> np.ndarray:
    """Two-way (day moving blocks x symbols iid) bootstrap draws of ln(sum S / sum N)."""
    rng = np.random.default_rng(seed)
    nd, ns = S.shape[:2]
    out = np.empty(n_boot)
    for b in range(n_boot):
        wd, ws = C.block_weights(nd, block, rng), C.sym_weights(ns, rng)
        num, den = wd @ S @ ws, wd @ N @ ws
        out[b] = math.log(num / den) if den > 0 and num > 0 else np.nan
    return out


def boot_se_logmean(df: pl.DataFrame, col: str, n_boot: int = 200) -> float:
    S, N, _, _ = cells(df, col)
    d = boot_logmean(S, N, n_boot=n_boot)
    return float(np.nanstd(d, ddof=1))


def analytic_logmean(S: np.ndarray, N: np.ndarray, lag: int = NW_LAG_DAYS) -> dict:
    """Delta-method SE of ln(Ybar), two-way: NW over days + symbol clusters - cell heteroskedastic (Cameron-Gelbach-Miller)."""
    tot_s, tot_n = S.sum(), N.sum()
    ybar = tot_s / tot_n
    z = S - ybar * N                       # per (day, symbol) influence (times total N)
    zd = z.sum(axis=1)
    nd = len(zd)
    v_day = C.nw_var_mean(zd, lag) * nd * nd
    zs = z.sum(axis=0)
    g = len(zs)
    v_sym = g / (g - 1) * float(zs @ zs) if g > 1 else float("nan")
    v_cell = float((z * z).sum())
    v = v_day + v_sym - v_cell
    if not np.isfinite(v) or v <= 0:
        v = max(v_day, v_sym)
    se = math.sqrt(v) / tot_n / ybar
    return {"ybar": ybar, "B": math.log(ybar), "se": se, "se_day": math.sqrt(max(v_day, 0)) / tot_n / ybar,
            "se_sym": math.sqrt(max(v_sym, 0)) / tot_n / ybar}


def logmean_stat(df: pl.DataFrame, col: str) -> dict:
    S, N, days, syms = cells(df, col)
    an = analytic_logmean(S, N)
    draws = boot_logmean(S, N)
    vals = df.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan())[col].to_numpy()
    lv = np.log(vals[vals > 0])
    return {"B": an["B"], "ybar": an["ybar"], "se_analytic": an["se"], "se_day": an["se_day"], "se_sym": an["se_sym"],
            "boot": draws, "ci95": [float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))],
            "ci90": [float(np.nanquantile(draws, 0.05)), float(np.nanquantile(draws, 0.95))], "se_boot": float(np.nanstd(draws, ddof=1)),
            "median_ln": float(np.median(lv)) if len(lv) else None, "n": int(N.sum()), "days": len(days), "symbols": len(syms)}


def bias_rule(st: dict, d: int, seg: str) -> dict:
    """Registered rule of MRA-SIG-2 / -CARD for one segment. d = sign of the IS point estimate."""
    B, draws = st["B"], st["boot"]
    x = d * draws
    p = C.p_ge_boot(x, NULL_EDGE)                                   # H0: d B <= 0.05
    z = (d * B - NULL_EDGE) / st["se_analytic"] if st["se_analytic"] > 0 else float("nan")
    p_an = C.norm_sf(z) if np.isfinite(z) else 1.0
    alpha = 0.025 if seg == "IS" else 0.05
    passed = bool(d * B >= BAR and p < alpha)
    equiv = bool(C.p_le_boot(draws, BAR) < 0.05 and C.p_ge_boot(draws, -BAR) < 0.05)      # 90 % CI inside (-0.10, 0.10)
    wrong = bool(seg == "HO" and C.p_le_boot(x, 0.0) < 0.05)                                # significantly the other sign
    return {"pass": passed, "fail": bool(equiv or wrong), "p": p, "p_analytic": p_an, "alpha": alpha, "equivalence": equiv, "wrong_sign": wrong}


# ============================================================================ hour of day
def hod_stat(df: pl.DataFrame, col: str = "y_rb", lag: int = 2, n_boot: int = C.B_BOOT) -> dict:
    S, N, days, syms = cells(df, col, by_hour=True)       # (days, syms, 24)
    hrs = np.flatnonzero(N.sum(axis=(0, 1)) > 0)          # hours present (all 24 on real data)
    S, N = S[:, :, hrs], N[:, :, hrs]
    H = len(hrs)
    Sh, Nh = S.sum(axis=(0, 1)), N.sum(axis=(0, 1))
    yh = Sh / Nh
    b = np.log(yh)
    # day influence on ln ybar_h: psi[d, h] = (S_dh - ybar_h N_dh) / (ybar_h N_h)
    Sd, Nd = S.sum(axis=1), N.sum(axis=1)
    psi = (Sd - yh[None, :] * Nd) / (yh * Nh)[None, :]
    nd = psi.shape[0]
    e = psi - psi.mean(axis=0, keepdims=True)
    V = e.T @ e
    for k in range(1, lag + 1):
        G = e[k:].T @ e[:-k]
        V += (1 - k / (lag + 1)) * (G + G.T)
    V *= nd / (nd - 1)
    R = np.hstack([-np.ones((H - 1, 1)), np.eye(H - 1)])
    rb = R @ b
    W = float(rb @ np.linalg.solve(R @ V @ R.T, rb))
    p = C.chi2_sf(W, H - 1)
    rng = np.random.default_rng(C.SEED + 7)
    spreads = np.empty(n_boot)
    ns = S.shape[1]
    for i in range(n_boot):
        wd, ws = C.block_weights(nd, BLOCK_DAYS, rng), C.sym_weights(ns, rng)
        sh = np.einsum("d,dsh,s->h", wd, S, ws)
        nh = np.einsum("d,dsh,s->h", wd, N, ws)
        bb = np.log(sh / nh)
        spreads[i] = bb.max() - bb.min()
    spread = float(b.max() - b.min())
    return {"b_hour": b.tolist(), "hours": hrs.tolist(), "spread": spread, "argmax": int(hrs[b.argmax()]), "argmin": int(hrs[b.argmin()]), "wald": W, "p_wald": p, "df": H - 1,
            "spread_p95": float(np.nanquantile(spreads, 0.95)), "spread_ci90": [float(np.nanquantile(spreads, 0.05)), float(np.nanquantile(spreads, 0.95))],
            "n": int(N.sum()), "days": nd}


def hod_rule(st: dict) -> dict:
    return {"pass": bool(st["p_wald"] < 0.05 and st["spread"] >= BAR), "fail": bool(st["spread_p95"] < BAR), "p": st["p_wald"], "p_analytic": st["p_wald"]}


# ============================================================================ QLIKE
def ql_stat(df: pl.DataFrame, lag: int = 7, n_boot: int = C.B_BOOT) -> dict:
    d = df.with_columns(pl.col("t").dt.date().alias("day")).group_by("day").agg(pl.col("dql").mean(), pl.col("ql_b").mean(), pl.col("ql_a").mean(), pl.len().alias("n")).sort("day")
    x = d["dql"].to_numpy()
    m = float(x.mean())
    se = math.sqrt(C.nw_var_mean(x, lag))
    t = m / se if se > 0 else float("nan")
    p = C.norm_sf(t) if np.isfinite(t) else 1.0
    p_rev = C.norm_sf(-t) if np.isfinite(t) else 1.0
    rel = m / float(d["ql_b"].mean())
    rng = np.random.default_rng(C.SEED + 11)
    nd = len(x)
    bm = np.array([float(C.block_weights(nd, BLOCK_DAYS, rng) @ x) / nd for _ in range(n_boot)])
    return {"mean_dql": m, "se_nw": se, "t": t, "p": p, "p_rev": p_rev, "rel": rel, "ql_a": float(d["ql_a"].mean()), "ql_b": float(d["ql_b"].mean()),
            "p_boot": C.p_ge_boot(bm, 0.0), "days": nd, "n": int(d["n"].sum())}


def ql_rule(st: dict) -> dict:
    return {"pass": bool(st["p"] < 0.05 and st["rel"] >= 0.02), "fail": bool(st["p_rev"] < 0.05), "p": st["p"], "p_analytic": st["p"]}


_ = (UTC,)
