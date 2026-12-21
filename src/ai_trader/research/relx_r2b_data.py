"""RELX-R2b data: one streaming pass per symbol over the R1 Binance 1m panels (+ Bybit 5m / 1m targets, Binance 5m metrics)
-> symbol x day cross-product matrices for the 1m-resolution tests and compact hourly / 15m / 5m / burst panels for the rest.
Block RELX-R2b (registered 8d6bdf2, operational clarifications in research/hypotheses.yaml).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_data q        -> S quantiles (IS member origins, S only)
    ... leaders                                                                       -> BTC / ETH S on the global 5m origin grid
    ... pass [--only SYM ...]                                                         -> cp/, hourly/, m15/, m5/, burst/ per symbol
    ... merge                                                                         -> hourly.parquet, m15.parquet, m5.parquet, burst.parquet
    ... s38                                                                           -> H-RELX-38 sequence sample (subset S38)

Conventions (clarification block): minute bar i covers [t_i, t_i + 1m) and is known at t_i + 1m. Origins T_o on the 5-minute
grid; the flow at T_o is the 1m bar ending at T_o (minute index 5 o - 1). Bybit C5(T_o) = close of the 5m bar ending at T_o.
Right edge 2026-12-18 21:00 UTC. Never SPY / SPYUSDT.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import polars as pl

from ai_trader.research import relx_data as RD
from ai_trader.research import relx_r2a_data as R

ROOT = R.ROOT
OUT = ROOT / "data" / "research" / "relx_r2b"
AS_OF = R.AS_OF_MS
CUT = R.CUTOFF_MS
G0 = R.START_MS                       # 2021-01-01 global origin
MIN = 60_000
M5 = 300_000
M15 = 900_000
HOUR, DAY = R.HOUR, R.DAY
HB = (1, 5, 15, 60, 240)              # Binance target horizons (min)
HY = (5, 15, 60, 240)                 # Bybit target horizons (min)
NLAG = 6                              # S_t .. S_t-5
NAR = 5                               # r1_t .. r1_t-4 (scaled by sig1_t)
GAM_Q = (0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.999)
QGRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
SEED = 20261221
XCOLS = (["c"] + [f"S{j}" for j in range(NLAG)] + [f"a{j}" for j in range(NAR)] + ["SB", "SE", "B1", "B2"]
         + [f"T{k}" for k in range(len(GAM_Q))])
KX = len(XCOLS)                       # 23


def refuse_spy(syms) -> list[str]:
    return R.refuse_spy(syms)


def symbols() -> list[str]:
    u = json.loads((RD.OUT / "universe.json").read_text(encoding="utf-8"))["symbols"]
    return refuse_spy(sorted(x["bybit"] for x in u))


# ------------------------------------------------------------------ pure helpers (tested)


def daily_median_prev(Q: np.ndarray, w: int = 30, need: int = 20) -> np.ndarray:
    """Q: (n_days, per_day) values (NaN = missing). out[d] = median of the finite values of days d-w .. d-1 if at least `need`
    of those days have any finite value, else NaN (known at the start of day d)."""
    nd = Q.shape[0]
    out = np.full(nd, np.nan)
    has = np.isfinite(Q).any(1)
    for d in range(nd):
        a = max(0, d - w)
        if d - a < need or has[a:d].sum() < need:
            continue
        v = Q[a:d].ravel()
        v = v[np.isfinite(v)]
        if len(v):
            out[d] = float(np.median(v))
    return out


def daily_mean_prev(x: np.ndarray, w: int = 30, need: int = 20) -> np.ndarray:
    """Per-day series x (NaN = missing day): mean of days d-w .. d-1 (>= need finite)."""
    fin = np.isfinite(x)
    c = np.r_[0.0, np.cumsum(np.where(fin, x, 0.0))]
    cn = np.r_[0, np.cumsum(fin)]
    d = np.arange(len(x))
    a = np.maximum(0, d - w)
    n = cn[d] - cn[a]
    return np.where(n >= need, (c[d] - c[a]) / np.maximum(n, 1), np.nan)


def flow_S(qv: np.ndarray, buy: np.ndarray, M: np.ndarray) -> np.ndarray:
    """S = (buy - sell) / M with sell = qv - buy; 0 on zero-volume minutes; NaN where the minute is missing or M undefined."""
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (2.0 * buy - qv) / M
    s = np.where(qv == 0, 0.0, s)
    return np.where(np.isfinite(qv) & np.isfinite(M) & (M > 0), s, np.nan)


def rcs_basis(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Harrell restricted cubic spline nonlinear terms (K = len(k) knots -> K - 2 columns), normalised by (k_K - k_1)^2."""
    K = len(k)
    p3 = lambda v: np.maximum(v, 0.0) ** 3
    sc = (k[-1] - k[0]) ** 2
    cols = []
    for j in range(K - 2):
        c = (p3(x - k[j]) - p3(x - k[K - 2]) * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2])
             + p3(x - k[K - 1]) * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2]))
        cols.append(c / sc)
    return np.column_stack(cols)


def rcs_deriv(x: float, k: np.ndarray) -> np.ndarray:
    """d/dx of the rcs_basis columns at x."""
    K = len(k)
    p2 = lambda v: 3.0 * max(v, 0.0) ** 2
    sc = (k[-1] - k[0]) ** 2
    return np.array([(p2(x - k[j]) - p2(x - k[K - 2]) * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2])
                      + p2(x - k[K - 1]) * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2])) / sc for j in range(K - 2)])


def kalman_rw(y: np.ndarray, x: np.ndarray, q: float, r: float, lam0: float = 0.0, p0: float = 1.0,
              chunk: int = 400_000) -> tuple[np.ndarray, float]:
    """Scalar random-walk-coefficient Kalman filter for y_t = lam_t x_t + e_t, e ~ N(0, r), lam_t = lam_t-1 + w, w ~ N(0, q).
    Steps with non-finite y / x or x == 0 only add q to P. Returns the filtered lam_t (uses data <= t) and the Gaussian
    log-likelihood of the one-step predictions."""
    n = len(y)
    out = np.empty(n)
    lam, P, ll = lam0, p0, 0.0
    log, two_pi = math.log, math.log(2 * math.pi)
    for a in range(0, n, chunk):
        ys = y[a:a + chunk].tolist()
        xs = x[a:a + chunk].tolist()
        res = [0.0] * len(ys)
        for i, (yi, xi) in enumerate(zip(ys, xs)):
            P += q
            if xi == xi and yi == yi and xi != 0.0:
                F = xi * xi * P + r
                v = yi - lam * xi
                K = P * xi / F
                lam += K * v
                P -= K * xi * P
                ll -= 0.5 * (two_pi + log(F) + v * v / F)
            res[i] = lam
        out[a:a + chunk] = res
    return out, ll


def vpin_at(qv: np.ndarray, buy: np.ndarray, V: np.ndarray, ends: np.ndarray, nb: int = 50) -> np.ndarray:
    """Volume-clock imbalance: minute volumes normalised by the per-minute bucket size V (NaN -> 0); buckets = unit steps of
    the cumulative normalised volume U; bucket imbalance |2 dB - 1| with the cumulative normalised buy volume B interpolated
    at the bucket boundaries; value at minute index e (after minute e) = mean over the last nb complete buckets."""
    ok = np.isfinite(qv) & np.isfinite(buy) & np.isfinite(V) & (V > 0)
    u = np.where(ok, qv / np.where(ok, V, 1.0), 0.0)
    b = np.where(ok, buy / np.where(ok, V, 1.0), 0.0)
    U = np.r_[0.0, np.cumsum(u)]
    B = np.r_[0.0, np.cumsum(b)]
    kmax = int(np.floor(U[-1]))
    out = np.full(len(ends), np.nan)
    if kmax < nb + 1:
        return out
    ks = np.arange(0, kmax + 1, dtype=float)
    keep = np.r_[True, np.diff(U) > 0]                     # strictly increasing support for interp
    Bk = np.interp(ks, U[keep], B[keep])
    imb = np.abs(2.0 * np.diff(Bk) - 1.0)
    ci = np.r_[0.0, np.cumsum(imb)]
    K = np.floor(U[np.minimum(ends + 1, len(U) - 1)]).astype(int)   # complete buckets after minute e
    good = K >= nb
    out[good] = (ci[K[good]] - ci[K[good] - nb]) / nb
    return out


def cp_days(Z, ok: np.ndarray, per_day: int, chunk_days: int = 60, off: int = 0) -> np.ndarray:
    """Z: (rows, k) array or list of column blocks [(rows, k1), (rows, k2), ...]; ok: row mask. Day d = rows
    off + d * per_day .. off + (d + 1) * per_day - 1 (rows past the end count as invalid). -> (n_days, k, k) cross-products of
    the valid rows per day (float64, chunked, no full copy)."""
    blocks = Z if isinstance(Z, list | tuple) else [Z]
    n = blocks[0].shape[0]
    k = sum(b.shape[1] for b in blocks)
    nd = (n - off + per_day - 1) // per_day if off else n // per_day
    out = np.zeros((nd, k, k))
    for a in range(0, nd, chunk_days):
        b = min(nd, a + chunk_days)
        lo, hi = off + a * per_day, off + b * per_day
        hi_c = min(hi, n)
        Zc = np.zeros((hi - lo, k))
        Zc[: hi_c - lo] = np.concatenate([blk[lo:hi_c].astype(np.float64) for blk in blocks], 1)
        okc = np.zeros(hi - lo, bool)
        okc[: hi_c - lo] = ok[lo:hi_c]
        Zc[~okc] = 0.0
        np.nan_to_num(Zc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        Zc = Zc.reshape(b - a, per_day, k)
        out[a:b] = np.einsum("dik,dil->dkl", Zc, Zc, optimize=True)
    return out


def daily_med_mad_prev(Q: np.ndarray, w: int = 30, need: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """As daily_median_prev, plus the MAD (median |v - median|) of the same trailing values."""
    nd = Q.shape[0]
    med, mad = np.full(nd, np.nan), np.full(nd, np.nan)
    has = np.isfinite(Q).any(1)
    for d in range(nd):
        a = max(0, d - w)
        if d - a < need or has[a:d].sum() < need:
            continue
        v = Q[a:d].ravel()
        v = v[np.isfinite(v)]
        if len(v):
            m = float(np.median(v))
            med[d], mad[d] = m, float(np.median(np.abs(v - m)))
    return med, mad


# ------------------------------------------------------------------ per-symbol minute arrays


class Minutes:
    """Binance 1m arrays of one symbol on a full-day minute grid (n_days x 1440, flattened), with S, r1, sig1."""

    def __init__(self, sym: str, with_sig: bool = True) -> None:
        # = relx_data.load_klines (trim_dead + prices_f64) on the needed columns only (memory)
        fs = sorted((RD.KL / sym).glob("*.parquet"))
        self.sym = sym
        self.ok = bool(fs)
        if not self.ok:
            return
        d = pl.concat([pl.read_parquet(f, columns=["ts", "px_exp", "close", "quote_vol", "buy_q"]) for f in fs]).sort("ts")
        d = RD.prices_f64(RD.trim_dead(d)).filter(pl.col("ts") + MIN <= AS_OF).select("ts", "close", "quote_vol", "buy_q")
        if d.height < 1440 * 40:
            self.ok = False
            return
        ts = d["ts"].to_numpy().astype(np.int64)
        self.day0 = int(ts[0] // DAY * DAY)
        self.nd = int((ts[-1] - self.day0) // DAY + 1)
        n = self.nd * 1440
        i = (ts - self.day0) // MIN
        self.n = n

        def grid(c):
            o = np.full(n, np.nan)
            o[i] = d[c].to_numpy().astype(float)
            return o

        self.close, self.qv, self.buy = grid("close"), grid("quote_vol"), grid("buy_q")
        del d
        Q = self.qv.reshape(self.nd, 1440)
        self.Md = daily_median_prev(Q)
        self.dmean = daily_mean_prev(np.where(np.isfinite(Q).sum(1) > 0, np.nansum(Q, 1), np.nan))   # trailing mean daily qv
        self.S = flow_S(self.qv, self.buy, np.repeat(self.Md, 1440))
        lc = np.log(np.where(self.close > 0, self.close, np.nan))
        self.lc = lc
        self.r1 = np.r_[np.nan, np.diff(lc)]
        self.sig1 = R.ewma_sig(self.r1) if with_sig else None
        self.days_ms = self.day0 + np.arange(self.nd) * DAY

    def member_days(self) -> tuple[np.ndarray, np.ndarray]:
        tier = R.tier_of(self.sym, self.days_ms)
        return R.member_c(self.sym, self.days_ms, tier), tier


def bybit_c5(sym: str, day0: int, nd: int) -> np.ndarray:
    """Bybit 5m closes on the local 5m grid (bar open day0 + k * 5m), R2a store logic (VOLTF 5m majors 2022-24, DCX k5 2025+)."""
    out = np.full(nd * 288, np.nan)
    k = R._k5(sym)
    if k.height == 0:
        return out
    k = k.filter((pl.col("ts") + M5 <= AS_OF) & (pl.col("ts") >= day0))
    j = (k["ts"].to_numpy().astype(np.int64) - day0) // M5
    m = j < len(out)
    out[j[m]] = k["close"].to_numpy().astype(float)[m]
    return out


def bybit_c1(sym: str, day0: int, nd: int) -> np.ndarray | None:
    p = R.DCX_RAW / "k1" / f"{sym}.parquet"
    if not p.exists():
        return None
    out = np.full(nd * 1440, np.nan)
    k = pl.read_parquet(p, columns=["ts", "close"]).filter((pl.col("ts") + MIN <= AS_OF) & (pl.col("ts") >= day0))
    j = (k["ts"].to_numpy().astype(np.int64) - day0) // MIN
    m = j < len(out)
    out[j[m]] = k["close"].to_numpy().astype(float)[m]
    return out


def shift(a: np.ndarray, k: int) -> np.ndarray:
    """b[i] = a[i + k] (NaN outside)."""
    b = np.full(len(a), np.nan)
    if k >= 0:
        b[: len(a) - k] = a[k:]
    else:
        b[-k:] = a[: len(a) + k]
    return b


# ------------------------------------------------------------------ pass 0: S quantiles


def q_pass() -> dict:
    vals = []
    import gc

    for s in symbols():
        M = Minutes(s, with_sig=False)
        if not M.ok:
            continue
        mem, _ = M.member_days()
        o = np.arange(1, M.nd * 288)
        m = 5 * o - 1
        t = M.day0 + o * M5
        keep = mem[(t - 1) // DAY - M.day0 // DAY] & (t < CUT)
        v = M.S[m][keep]
        vals.append(v[np.isfinite(v)].astype(np.float32))
        print(s, len(vals[-1]), flush=True)
        del M
        gc.collect()
    v = np.concatenate(vals).astype(float)
    a = np.abs(v)
    q = {"n": len(v), "knots": [float(np.quantile(v, p)) for p in (0.05, 0.35, 0.65, 0.95)], "median": float(np.median(v)),
         "gam": [float(np.quantile(a, p)) for p in GAM_Q], "gam_q": list(GAM_Q), "burst_q99": float(np.quantile(a, 0.99)),
         "abs_q995": float(np.quantile(a, 0.995)), "sd": float(v.std())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "q.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
    print(json.dumps(q))
    return q


def leaders() -> None:
    """BTC / ETH flow S at every global 5m origin (index (T - G0) / 5m)."""
    n = (AS_OF - G0) // M5 + 1
    out = {}
    for s in ("BTCUSDT", "ETHUSDT"):
        M = Minutes(s)
        o = np.arange(1, M.nd * 288)
        t = M.day0 + o * M5
        g = np.full(n, np.nan)
        gi = (t - G0) // M5
        m = (gi >= 0) & (gi < n)
        g[gi[m]] = M.S[5 * o[m] - 1]
        out[s] = g.astype(np.float32)
    np.savez(OUT / "leaders.npz", **out)


# ------------------------------------------------------------------ main per-symbol pass


def kalman_symbol(M: Minutes) -> np.ndarray:
    """lambda_t of y = r1 / sig1_t-1 on S; Q / R by likelihood on the first 60 (14 if listed after 2026-05) days of data."""
    y = M.r1 / shift(M.sig1, -1)
    x = M.S
    fin = np.flatnonzero(np.isfinite(y) & np.isfinite(x))
    if len(fin) < 10_000:
        return np.full(M.n, np.nan)
    first = fin[0]
    span = (14 if M.day0 >= 1777593600000 else 60) * 1440            # 2026-05-01
    seg = slice(first, min(M.n, first + span))
    r = float(np.nanvar(y[seg]))
    best = None
    for qq in QGRID:
        _, ll = kalman_rw(y[seg], x[seg], qq * r, r)
        if best is None or ll > best[1]:
            best = (qq, ll)
    lam, _ = kalman_rw(y, x, best[0] * r, r)
    return lam


def process(sym: str, q: dict, lead: dict) -> dict | None:
    M = Minutes(sym)
    if not M.ok:
        return None
    mem, tier = M.member_days()
    if not mem.any():
        return {"sym": sym, "skip": "no member days"}
    nd, day0 = M.nd, M.day0
    gday0 = (day0 - G0) // DAY
    knots = np.array(q["knots"])
    gam = np.array(q["gam"])
    # ---- 5m-origin design
    no = nd * 288
    o = np.arange(no)
    m = 5 * o - 1
    mm = np.where(m >= 0, m, 0)

    def at(a, k=0):
        idx = mm - k
        v = np.where((m - k >= 0) & (idx < M.n), a[np.clip(idx, 0, M.n - 1)], np.nan)
        return v

    S0 = at(M.S)
    sg = at(M.sig1)
    X = np.empty((no, KX), np.float32)
    X[:, 0] = 1.0
    for j in range(NLAG):
        X[:, 1 + j] = at(M.S, j)
    for j in range(NAR):
        X[:, 1 + NLAG + j] = at(M.r1, j) / sg
    t_o = day0 + o * M5
    gi = (t_o - G0) // M5
    gin = (gi >= 0) & (gi < len(lead["BTCUSDT"]))
    for c, s in ((1 + NLAG + NAR, "BTCUSDT"), (2 + NLAG + NAR, "ETHUSDT")):
        X[:, c] = np.where(gin, lead[s][np.clip(gi, 0, len(lead[s]) - 1)], np.nan)
    X[:, 14:16] = rcs_basis(np.nan_to_num(S0), knots)
    for k in range(len(gam)):
        X[:, 16 + k] = S0 * (np.abs(S0) > gam[k])
    X[~np.isfinite(S0), 14:] = np.nan
    lcm = at(M.lc)
    Yb = np.column_stack([(at(M.lc, -h) - lcm) / (sg * math.sqrt(h)) for h in HB]).astype(np.float32)
    c5 = bybit_c5(sym, day0, nd)
    l5 = np.log(np.where(c5 > 0, c5, np.nan))
    l5o = np.where(o >= 1, l5[np.clip(o - 1, 0, no - 1)], np.nan)
    Yy = np.column_stack([(shift(l5o, h // 5) - l5o) / (sg * math.sqrt(h)) for h in HY]).astype(np.float32)
    # member day of the origin = UTC day of the flow bar's open (t_o - 1m)
    dloc = np.clip((t_o - MIN - day0) // DAY, 0, nd - 1)
    memo = mem[dloc] & (o >= 1)
    xok = np.isfinite(X).all(1)
    okb = memo & xok & np.isfinite(Yb).all(1)
    oky = memo & xok & np.isfinite(Yy).all(1)
    # per-day cross-products; the origin o belongs to day dloc (origins 288 d + 1 .. 288 (d + 1) -> shift by one)
    # origins 288 d + 1 .. 288 (d + 1) belong to flow-bar day d -> row offset 1
    cpb = cp_days([X, Yb], okb, 288, off=1)[:nd]
    cpy = cp_days([X, Yy], oky, 288, off=1)[:nd]
    keepb = cpb[:, 0, 0] > 0
    keepy = cpy[:, 0, 0] > 0
    res = {"days_b": (gday0 + np.flatnonzero(keepb)).astype(np.int32), "cp_b": cpb[keepb].astype(np.float32),
           "days_y": (gday0 + np.flatnonzero(keepy)).astype(np.int32), "cp_y": cpy[keepy].astype(np.float32),
           "tier_b": tier[keepb].astype(np.int8), "tier_y": tier[keepy].astype(np.int8)}
    if sym in ("BTCUSDT", "ETHUSDT"):
        c1 = bybit_c1(sym, day0, nd)
        if c1 is not None:
            l1 = np.log(np.where(c1 > 0, c1, np.nan))
            yb1 = (at(l1, -1) - at(l1)) / sg
            Z1 = np.column_stack([X[:, :1 + NLAG + NAR], yb1, Yb[:, 0]])
            ok1 = memo & np.isfinite(Z1).all(1)
            cp1 = cp_days(Z1, ok1, 288, off=1)[:nd]
            k1 = cp1[:, 0, 0] > 0
            res.update({"days_1": (gday0 + np.flatnonzero(k1)).astype(np.int32), "cp_1": cp1[k1].astype(np.float32)})
    np.savez(OUT / "cp" / f"{sym}.npz", **res)
    yb15 = Yb[:, 2].copy()
    yy = Yy[:, :3].copy()
    nrow_b, nrow_y = int(okb.sum()), int(oky.sum())
    del X, Yb, Yy, res, cpb, cpy, okb, oky, xok, lcm
    import gc

    gc.collect()
    # ---- Kalman lambda and its daily trailing median / MAD over 5m origins
    lam = kalman_symbol(M)
    lo = at(lam)
    LO = np.r_[lo[1:], np.nan].reshape(nd, 288)
    lmed, lmad = daily_med_mad_prev(LO)
    lmed_o = lmed[dloc]
    lmad_o = lmad[dloc]
    lamH_o = (lo > lmed_o).astype(float)
    lamH_o[~(np.isfinite(lo) & np.isfinite(lmed_o))] = np.nan
    lamD_o = np.clip((lo - lmed_o) / np.where(lmad_o > 0, lmad_o, np.nan), -5, 5)
    # ---- bursts
    bmask = memo & np.isfinite(S0) & (np.abs(S0) > q["burst_q99"])
    if bmask.any():
        pl.DataFrame({"sym": sym, "ts": t_o[bmask], "S": S0[bmask], "lamH": lamH_o[bmask], "lamD": lamD_o[bmask],
                      "y15": yy[bmask, 1], "y15_bn": yb15[bmask], "y5": yy[bmask, 0], "y60": yy[bmask, 2],
                      "tier": tier[dloc[bmask]]}).write_parquet(OUT / "burst" / f"{sym}.parquet")
    # ---- hourly
    nh = nd * 24
    H = lambda a: a.reshape(nh, 60)
    S2, q2, b2, r2 = H(M.S), H(M.qv), H(M.buy), H(M.r1)
    nmin = np.isfinite(q2).sum(1)
    cumS = np.where(np.isfinite(S2).sum(1) >= 57, np.nansum(S2, 1), np.nan)
    qvh = np.nansum(q2, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tfi = np.where(qvh > 0, (2 * np.nansum(b2, 1) - qvh) / qvh, np.nan)
    rvb = np.where(np.isfinite(r2).sum(1) >= 57, np.nansum(r2 * r2, 1), np.nan)
    ends = np.arange(nh) * 60 + 59
    V = np.repeat(M.dmean / 50.0, 1440) / 1.0
    vp = vpin_at(M.qv, M.buy, V, ends)
    lam_h = lam[ends]
    hdl = np.arange(nh) // 24
    lamH_h = np.where(np.isfinite(lam_h) & np.isfinite(lmed[hdl]), (lam_h > lmed[hdl]).astype(float), np.nan)
    lamD_h = np.clip((lam_h - lmed[hdl]) / np.where(lmad[hdl] > 0, lmad[hdl], np.nan), -5, 5)
    r5 = np.r_[np.nan, np.diff(l5)]
    R5 = r5.reshape(nh, 12)
    n5 = np.isfinite(R5).sum(1)
    rvy = np.where(n5 == 12, np.nansum(R5 * R5, 1), np.nan)
    ts_h = day0 + np.arange(nh) * HOUR
    hcols = {"sym": sym, "ts": ts_h, "cumS": cumS, "nmin": nmin.astype(np.int16), "tfi": tfi, "qv": qvh, "rv_bn": rvb,
             "vpin": vp, "lam": lam_h, "lamH": lamH_h, "lamD": lamD_h, "rv_by": rvy, "n5": n5.astype(np.int8)}
    met = RD.load_metrics(sym)
    mc = {"oi": np.full(nh, np.nan)}
    for nm in ("tt", "ac", "tk"):
        mc[f"{nm}_sum"] = np.zeros(nh)
        mc[f"{nm}_n"] = np.zeros(nh, np.int16)
    if met.height:
        t5 = met["ts5"].to_numpy().astype(np.int64)
        hi = (t5 - day0) // HOUR
        ok = (hi >= 0) & (hi < nh) & (t5 + M5 <= AS_OF)
        hi = hi[ok]
        oi = met["sum_open_interest"].to_numpy().astype(float)[ok]
        # last OI row of each hour (rows sorted by ts5); usable at the hour close (ts5 + 5m <= close)
        last = np.full(nh, -1)
        last[hi] = np.arange(len(hi))
        mc["oi"] = np.where(last >= 0, oi[np.maximum(last, 0)], np.nan)
        for nm, col, lg in (("tt", "sum_toptrader_long_short_ratio", False), ("ac", "count_long_short_ratio", False),
                            ("tk", "sum_taker_long_short_vol_ratio", True)):
            v = met[col].cast(pl.Float64).fill_null(float("nan")).to_numpy()[ok]
            g = np.isfinite(v) & (v > 0)
            vv = np.log(v[g]) if lg else v[g]
            mc[f"{nm}_sum"] = np.bincount(hi[g], vv, minlength=nh)
            mc[f"{nm}_n"] = np.bincount(hi[g], minlength=nh).astype(np.int16)
        oi_f = pl.Series(mc["oi"]).fill_nan(None).fill_null(strategy="forward", limit=1).fill_null(float("nan")).to_numpy()
        mc["oi"] = oi_f
    hcols.update(mc)
    hcols["member"] = mem[hdl]
    hcols["tier"] = tier[hdl]
    hf = pl.DataFrame(hcols).filter((pl.col("nmin") > 0) & (pl.col("ts") + HOUR <= AS_OF))
    hf.write_parquet(OUT / "hourly" / f"{sym}.parquet", compression="zstd")
    nhours = hf.height
    del hf, hcols, mc, met, S2, q2, b2, r2, lam, lo, LO, yy, yb15
    M.close = M.lc = M.r1 = None
    gc.collect()
    # ---- 15m (Bybit r15 / sig15 on the full series, flow sums; Binance TFI parts for H-RELX-37)
    n15 = nd * 96
    S3 = M.S.reshape(n15, 15)
    cumS15 = np.where(np.isfinite(S3).sum(1) >= 14, np.nansum(S3, 1), np.nan)
    q3, b3 = M.qv.reshape(n15, 15), M.buy.reshape(n15, 15)
    c5b = c5.reshape(n15, 3)
    C15 = np.where(np.isfinite(c5b).all(1), c5b[:, 2], np.nan)
    r15 = np.r_[np.nan, np.diff(np.log(np.where(C15 > 0, C15, np.nan)))]
    sig15 = R.ewma_sig(r15)
    d15 = np.arange(n15) // 96
    ts15 = day0 + np.arange(n15) * M15
    keep15 = (mem[d15] | (ts15 >= 1793491200000)) & (ts15 + M15 <= AS_OF)            # member days, plus all of 2026-11+
    pl.DataFrame({"sym": sym, "ts": ts15, "cumS": cumS15, "r": r15, "sig": sig15, "bq": np.nansum(b3, 1), "qv": np.nansum(q3, 1),
                  "ntr": (q3 > 0).sum(1).astype(np.int8), "member": mem[d15], "tier": tier[d15]}).filter(
        pl.Series(keep15)).write_parquet(OUT / "m15" / f"{sym}.parquet", compression="zstd")
    # ---- 5m panel for symbols ever T1 / T2 (H-RELX-30), 2024-12-01+
    if np.isin(R.tier_of(sym, np.arange(R.PIT_MS - 31 * DAY, AS_OF, DAY)), [1, 2]).any():
        S5 = M.S.reshape(no, 5)
        cs5 = np.where(np.isfinite(S5).all(1), S5.sum(1), np.nan)
        ts5 = day0 + o * M5
        k = ts5 >= 1733011200000
        pl.DataFrame({"sym": sym, "ts": ts5[k], "S5": cs5[k], "r5": r5[k], "tier": tier[(o // 288)[k]]}).write_parquet(
            OUT / "m5" / f"{sym}.parquet", compression="zstd")
    return {"sym": sym, "days_b": int(keepb.sum()), "days_y": int(keepy.sum()), "rows_b": nrow_b, "rows_y": nrow_y,
            "bursts": int(bmask.sum()), "hours": nhours}


def run_pass(only: list[str] | None = None) -> None:
    for sub in ("cp", "hourly", "m15", "m5", "burst"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    q = json.loads((OUT / "q.json").read_text(encoding="utf-8"))
    z = np.load(OUT / "leaders.npz")
    lead = {k: z[k].astype(float) for k in z.files}
    log = OUT / "pass.log"
    done = set()
    if log.exists() and not only:
        for ln in log.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(ln)["sym"])
            except Exception:
                pass
    import gc

    for s in (only or symbols()):
        if s in done:
            continue
        info = process(s, q, lead)
        gc.collect()
        if info is None:
            info = {"sym": s, "skip": "no data"}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")
        print(json.dumps(info), flush=True)


def merge() -> None:
    for sub in ("hourly", "m15", "m5", "burst"):
        fs = sorted((OUT / sub).glob("*.parquet"))
        if not fs:
            continue
        import pyarrow.parquet as pq

        w = None
        for f in fs:
            t = pl.read_parquet(f).with_columns(pl.col("sym").cast(pl.Utf8)).to_arrow()
            if w is None:
                w = pq.ParquetWriter(OUT / f"{sub}.parquet", t.schema, compression="zstd")
            w.write_table(t.cast(w.schema) if t.schema != w.schema else t)
        w.close()
        print(sub, len(fs), flush=True)


# ------------------------------------------------------------------ H-RELX-38 sample


def s38_design() -> dict:
    names, codes, d0 = R.tier_codes()
    u = {x["bybit"] for x in json.loads((RD.OUT / "universe.json").read_text(encoding="utf-8"))["symbols"]}
    cand = []
    for i, s in enumerate(names):
        if s in ("BTCUSDT", "ETHUSDT") or s not in u or "SPY" in s:
            continue
        if int(np.isin(codes[i], [2, 3]).sum()) < 300:
            continue
        fs = sorted((RD.KL / s).glob("*.parquet"))
        if fs and int(fs[0].stem) <= 2025 and pl.read_parquet(fs[0], columns=["ts"])["ts"].min() <= 1735689600000:
            cand.append(s)
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(sorted(cand), 8, replace=False).tolist())
    days = np.arange(1735689600000, AS_OF, DAY)
    dsel = np.sort(rng.choice(days, int(round(0.3 * len(days))), replace=False))
    return {"symbols": ["BTCUSDT", "ETHUSDT"] + pick, "candidates": len(cand), "days": dsel.tolist()}


def build_s38() -> dict:
    des = s38_design()
    dsel = set(des["days"])
    X, Y, T, SY = [], [], [], []
    for si, s in enumerate(des["symbols"]):
        M = Minutes(s)
        mem, _ = M.member_days()
        c5 = bybit_c5(s, M.day0, M.nd)
        l5 = np.log(np.where(c5 > 0, c5, np.nan))
        o = np.arange(1, M.nd * 288)
        t = M.day0 + o * M5
        dl = (t - MIN - M.day0) // DAY
        sel = (t % M15 == 0) & (t >= 1735689600000) & np.array([(M.day0 + int(d) * DAY) in dsel for d in dl]) & mem[dl]
        o = o[sel]
        m = 5 * o - 1
        y = (np.where(o - 1 + 1 < len(l5), l5[np.minimum(o, len(l5) - 1)], np.nan) - l5[o - 1]) / (M.sig1[m] * math.sqrt(5))
        idx = m[:, None] - np.arange(59, -1, -1)[None, :]
        okw = (idx >= 0).all(1)
        idx = np.clip(idx, 0, M.n - 1)
        sg = M.sig1[m][:, None]
        rr = M.r1[idx] / sg
        w = np.stack([rr, M.S[idx], np.abs(rr)], -1)
        ok = okw & np.isfinite(w).all((1, 2)) & np.isfinite(y)
        X.append(w[ok].astype(np.float32))
        Y.append(y[ok].astype(np.float32))
        T.append(t[sel][ok])
        SY.append(np.full(ok.sum(), si, np.int16))
        print(s, int(ok.sum()), flush=True)
    np.savez(OUT / "s38.npz", X=np.concatenate(X), y=np.concatenate(Y), ts=np.concatenate(T), sym=np.concatenate(SY),
             names=np.array(des["symbols"]))
    (OUT / "s38_design.json").write_text(json.dumps({k: v for k, v in des.items() if k != "days"} | {"n_days": len(des["days"])}),
                                         encoding="utf-8")
    return des


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["q", "leaders", "pass", "merge", "s38"])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
    if a.cmd == "q":
        q_pass()
    elif a.cmd == "leaders":
        leaders()
    elif a.cmd == "pass":
        run_pass(a.only)
    elif a.cmd == "merge":
        merge()
    else:
        build_s38()


if __name__ == "__main__":
    main()
