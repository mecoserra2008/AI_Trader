"""XG stage 2: tick-level H-XG-12..16 (research/hypotheses_pending/XG.yaml) on the compacted archives
(data/research/xg/ticks; the 11-16..27 top of book is reused from data/research/xt/bybit_hist) and, as a forward slice, on the
desk's live recorder (data/research/xt/live, local recv_ts on both legs). Public data only.

    python scripts/xg_stage2.py days [--days D ...]       per-day statistics -> data/research/xg/stage2_days.jsonl
    python scripts/xg_stage2.py forward --start ISO [--end ISO]   live-recorder slice -> data/research/xg/stage2_forward.json
    python scripts/xg_stage2.py aggregate                  pooled cells -> data/research/xg/stage2.json
    python scripts/xg_stage2.py breakeven                  A2 (H-XG-2) break-even maker fee per leg -> data/research/xg/a2_breakeven.json

Cost cases (diary 2026-11-30 00:31): primary = config/fees.yaml (XAUUSDT tradfi maker 0 / taker 2.75; XAUTUSDT crypto 2 / 5.5);
"registered" = maker 2.0 on both legs (the registration header). Session = the gold calendar in New York time. Everything is
point in time; the 1 s grid holds the state at the end of each second.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_trader.research import xg  # noqa: E402

TICKS = ROOT / "data" / "research" / "xg" / "ticks"
XT_HIST = ROOT / "data" / "research" / "xt" / "bybit_hist"
LIVE = ROOT / "data" / "research" / "xt" / "live"
OUT = ROOT / "data" / "research" / "xg"
REST = OUT / "rest"
LAT_MS = 1320
LAGS = np.arange(-10_000, 10_001, 100)
SYMS = ("XAUUSDT", "XAUTUSDT")
FEES = {"primary": {"maker": {"XAUUSDT": 0.0, "XAUTUSDT": 2.0}, "taker": {"XAUUSDT": 2.75, "XAUTUSDT": 5.5}},
        "registered": {"maker": {"XAUUSDT": 2.0, "XAUTUSDT": 2.0}, "taker": {"XAUUSDT": 2.75, "XAUTUSDT": 5.5}}}
H_TAKER = 2 * (2.75 + 5.5)                                              # 16.5: all-taker round trip of both legs
H_MAKER_EXIT = {c: 2.75 + 5.5 + f["maker"]["XAUUSDT"] + f["maker"]["XAUTUSDT"] for c, f in FEES.items()}  # 10.25 / 12.25
SIZES = ("1k", "5k", "20k")
LEAD_VARIANTS = [(1320, 3.0, 30_000), (21_200, 3.0, 30_000), (1320, 2.0, 30_000), (1320, 5.0, 30_000), (1320, 3.0, 5_000),
                 (1320, 3.0, 60_000)]
HORIZONS = (1000, 5000, 30_000, 60_000)


def log(msg: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S} {msg}", flush=True)


def vkey(v) -> str:
    return f"d{v[0]}_t{v[1]}_h{v[2] // 1000}"


# ------------------------------------------------------------------------------------------------------------ loading
def _rd(paths, cols):
    for p in paths:
        if p.exists():
            return pl.read_parquet(p, columns=cols)
    return None


def hist_inputs(day: str) -> dict:
    d0 = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())
    inp = {"label": day, "secs": np.arange(d0, d0 + 86_400, dtype=np.int64), "clock": "archive publication ts (exchange)"}
    for s in SYMS:
        inp[f"tob_{s}"] = _rd([TICKS / "tob" / s / f"{day}.parquet", XT_HIST / "book" / s / f"{day}.parquet"],
                              ["ts", "bid", "bid_sz", "ask", "ask_sz"])
        inp[f"grid_{s}"] = _rd([TICKS / "grid" / s / f"{day}.parquet"], None)
        inp[f"tr_{s}"] = _rd([TICKS / "trades" / s / f"{day}.parquet", XT_HIST / "trades" / s / f"{day}.parquet"],
                             ["T", "side", "price", "size"])
    return inp


def live_inputs(t0_ms: int, t1_ms: int) -> dict:
    days = sorted({(datetime.fromtimestamp(t / 1000, UTC)).strftime("%Y-%m-%d") for t in range(t0_ms, t1_ms + 1, 3_600_000)}
                  | {datetime.fromtimestamp(t1_ms / 1000, UTC).strftime("%Y-%m-%d")})

    def read(stream: str, cols: list[str]) -> pl.DataFrame | None:
        parts = []
        for d in days:
            for f in sorted(glob.glob(str(LIVE / stream / f"date={d}" / "*.parquet"))):
                try:
                    df = pl.scan_parquet(f).select(cols).filter(
                        pl.col("symbol").is_in(SYMS) & (pl.col("recv_ts") >= t0_ms) & (pl.col("recv_ts") < t1_ms)).collect()
                except Exception:  # noqa: BLE001 - a part file being written: skip it
                    continue
                parts.append(df)
        return pl.concat(parts, how="vertical_relaxed") if parts else None

    secs = np.arange(t0_ms // 1000, t1_ms // 1000, dtype=np.int64)
    inp = {"label": f"forward {xg.utc(t0_ms)}..{xg.utc(t1_ms)}", "secs": secs, "clock": "local recv_ts (one clock)"}
    book = read("bybit_book", ["recv_ts", "symbol", "bid", "bid_sz", "ask", "ask_sz"])
    trades = read("bybit_trades", ["recv_ts", "symbol", "side", "price", "size"])
    depth = read("bybit_depth", ["recv_ts", "symbol", *[f"s{x}{z}" for x in ("b", "a") for z in SIZES]])
    for s in SYMS:
        b = book.filter(pl.col("symbol") == s).sort("recv_ts", maintain_order=True) if book is not None else None
        inp[f"tob_{s}"] = b.select(pl.col("recv_ts").alias("ts"), "bid", "bid_sz", "ask", "ask_sz") if b is not None and b.height else None
        t = trades.filter(pl.col("symbol") == s).sort("recv_ts", maintain_order=True) if trades is not None else None
        inp[f"tr_{s}"] = t.select(pl.col("recv_ts").alias("T"), "side", "price", "size") if t is not None and t.height else None
        dp = depth.filter(pl.col("symbol") == s).sort("recv_ts", maintain_order=True) if depth is not None else None
        if dp is not None and dp.height:
            tt = dp["recv_ts"].to_numpy()
            j = np.searchsorted(tt, (secs + 1) * 1000 - 1, side="right") - 1
            g = {"sec": secs}
            for c in [f"s{x}{z}" for x in ("b", "a") for z in SIZES]:
                v = dp[c].to_numpy().astype(float)
                g[c] = np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan)
            inp[f"grid_{s}"] = pl.DataFrame(g)
        else:
            inp[f"grid_{s}"] = None
    return inp


def funding_bp() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for s in SYMS:
        f = pl.read_parquet(REST / f"{s}_funding.parquet").sort("ts")
        out[s] = (f["ts"].to_numpy(), f["rate"].to_numpy() * 1e4)
    return out


# ------------------------------------------------------------------------------------------------------------ helpers
def asof(t_src: np.ndarray, v: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    j = np.searchsorted(t_src, t_q, side="right") - 1
    return np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan)


def hy_parts(ta, pa, tb, pb, lags):
    """Hayashi-Yoshida numerators per lag and the two sums of squares (days can be pooled / bootstrapped). A positive lag
    shifts B later: a peak at lag > 0 means A (XAUUSDT) moves first (as ai_trader.research.xt.hy_xcorr)."""
    ta, tb = np.asarray(ta, np.int64), np.asarray(tb, np.int64)
    ra, rb = np.diff(np.log(pa)), np.diff(np.log(pb))
    a0, a1 = ta[:-1], ta[1:]
    cb = np.concatenate([[0.0], np.cumsum(rb)])
    num = np.zeros(len(lags))
    for k, lag in enumerate(lags):
        b0, b1 = tb[:-1] - lag, tb[1:] - lag
        lo = np.searchsorted(b1, a0, side="right")
        hi = np.searchsorted(b0, a1, side="left")
        s = np.where(hi > lo, cb[np.maximum(hi, lo)] - cb[lo], 0.0)
        num[k] = float((ra * s).sum())
    return num, float((ra ** 2).sum()), float((rb ** 2).sum())


def vecm_is(p1: np.ndarray, p2: np.ndarray, maxlag: int = 10) -> dict:
    """VECM with cointegrating vector [1, -1], lags by BIC <= maxlag; Hasbrouck IS bounds (both Cholesky orderings) and the
    Gonzalo-Granger share, for leg 1."""
    y = np.column_stack([p1, p2]) * 1e4
    dy = np.diff(y, axis=0)
    z = y[:-1, 0] - y[:-1, 1]
    best = None
    for L in range(1, maxlag + 1):
        Y = dy[L:]
        cols = [np.ones(len(Y)), z[L:]]
        for k in range(1, L + 1):
            cols += [dy[L - k:-k, 0], dy[L - k:-k, 1]]
        Xm = np.column_stack(cols)
        B, *_ = np.linalg.lstsq(Xm, Y, rcond=None)
        E = Y - Xm @ B
        S = E.T @ E / len(Y)
        bic = math.log(np.linalg.det(S)) + Xm.shape[1] * 2 * math.log(len(Y)) / len(Y)
        if best is None or bic < best[0]:
            best = (bic, L, B, S)
    _, L, B, S = best
    alpha = B[1]
    G = np.eye(2)
    for k in range(L):
        G -= B[2 + 2 * k: 4 + 2 * k].T
    a_perp = np.array([alpha[1], -alpha[0]])
    b_perp = np.array([1.0, 1.0])
    psi = (np.outer(b_perp, a_perp) / float(a_perp @ G @ b_perp))[0]
    tot = float(psi @ S @ psi)
    shares = []
    for order in ((0, 1), (1, 0)):
        P = np.eye(2)[list(order)]
        F = np.linalg.cholesky(P @ S @ P.T)
        comp = (psi @ P.T @ F) ** 2 / tot
        shares.append(float(comp[order.index(0)]))
    return {"lags": L, "alpha": alpha.tolist(), "is_lo": min(shares), "is_hi": max(shares),
            "is_mid": (min(shares) + max(shares)) / 2, "gg": float(a_perp[0] / a_perp.sum()) if a_perp.sum() else None}


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def mid_changes(t, m, k):
    t, m = t[k], m[k]
    if len(t) == 0:
        return t, m
    ch = np.concatenate([[True], m[1:] != m[:-1]])
    return t[ch], m[ch]


# ------------------------------------------------------------------------------------------------------------ one window
def analyse(inp: dict, fund: dict, min_session_h: float = 4.0) -> dict:
    secs = inp["secs"]
    sess = xg.gold_open((secs // 60) * 60_000)
    seg = str(xg.segment_of(int(secs[0]) * 1000))
    out = {"label": inp["label"], "segment": seg, "session_secs": int(sess.sum()), "clock": inp["clock"]}
    X, T = inp["tob_XAUUSDT"], inp["tob_XAUTUSDT"]
    if X is None or T is None or X.height < 100 or T.height < 100:
        out["skip"] = "missing book"
        return out
    if sess.sum() < min_session_h * 3600:
        out["skip"] = f"< {min_session_h} h of gold session"
        return out
    t_lo, t_hi = int(secs[0]) * 1000, (int(secs[-1]) + 1) * 1000
    tx, mx = X["ts"].to_numpy(), ((X["bid"] + X["ask"]) / 2).to_numpy()
    tt, mt = T["ts"].to_numpy(), ((T["bid"] + T["ask"]) / 2).to_numpy()
    # ---------------- H-XG-12: HY on event-time mid changes (session only) + VECM information shares on the 1 s grid
    kx = xg.gold_open((tx // 60_000) * 60_000) & (tx >= t_lo) & (tx < t_hi)
    kt = xg.gold_open((tt // 60_000) * 60_000) & (tt >= t_lo) & (tt < t_hi)
    tx1, mx1 = mid_changes(tx, mx, kx)
    tt1, mt1 = mid_changes(tt, mt, kt)
    num, sxx, syy = hy_parts(tx1, mx1, tt1, mt1, LAGS)
    out["hy"] = {"num": num.tolist(), "sxx": sxx, "syy": syy, "n_x": int(len(tx1)), "n_t": int(len(tt1))}
    end = (secs + 1) * 1000 - 1
    bx, ax = asof(tx, X["bid"].to_numpy(), end), asof(tx, X["ask"].to_numpy(), end)
    bt, at = asof(tt, T["bid"].to_numpy(), end), asof(tt, T["ask"].to_numpy(), end)
    gx, gt = (bx + ax) / 2, (bt + at) / 2
    ok = sess & np.isfinite(gx) & np.isfinite(gt)
    lx, lt_ = np.log(gx), np.log(gt)
    out["spread_bp_median"] = {"XAUUSDT": float(np.nanmedian(1e4 * np.log(ax[ok] / bx[ok]))),
                               "XAUTUSDT": float(np.nanmedian(1e4 * np.log(at[ok] / bt[ok])))}
    try:
        out["vecm"] = vecm_is(lx[ok], lt_[ok]) if ok.sum() > 3600 else None
    except Exception as e:  # noqa: BLE001
        out["vecm"] = {"error": str(e)}
    tob = {"XAUUSDT": (tx, X["bid"].to_numpy(), X["ask"].to_numpy(), X["bid_sz"].to_numpy(), X["ask_sz"].to_numpy(), mx),
           "XAUTUSDT": (tt, T["bid"].to_numpy(), T["ask"].to_numpy(), T["bid_sz"].to_numpy(), T["ask_sz"].to_numpy(), mt)}
    lgrid = {"XAUUSDT": lx, "XAUTUSDT": lt_}
    # ---------------- H-XG-13: latency-adjusted taker trade on the lagging leg (both leader choices; chosen in aggregate)
    out["lead"] = {}
    for leader in SYMS:
        lag_sym = SYMS[1] if leader == SYMS[0] else SYMS[0]
        tL, bL, aL = tob[lag_sym][0], tob[lag_sym][1], tob[lag_sym][2]
        lL = lgrid[leader]
        res = {}
        for v in LEAD_VARIANTS:
            delay, thr, hold = v
            r5 = np.full(len(secs), np.nan)
            r5[5:] = 1e4 * (lL[5:] - lL[:-5])
            idx = np.flatnonzero(ok & np.isfinite(r5) & (np.abs(r5) >= thr))
            n, ssum, gsum, last_exit = 0, 0.0, 0.0, -1
            for i in idx:
                t_sig = (int(secs[i]) + 1) * 1000
                if t_sig <= last_exit:
                    continue
                side = 1 if r5[i] > 0 else -1
                t_in, t_out = t_sig + delay, t_sig + delay + hold
                j_in = np.searchsorted(tL, t_in, side="right") - 1
                j_out = np.searchsorted(tL, t_out, side="right") - 1
                if j_in < 0 or j_out < 0:
                    continue
                pin = aL[j_in] if side > 0 else bL[j_in]
                pout = bL[j_out] if side > 0 else aL[j_out]
                g = side * 1e4 * math.log(pout / pin)
                n += 1
                gsum += g
                ssum += g - 2 * FEES["primary"]["taker"][lag_sym]
                last_exit = t_out
            res[vkey(v)] = {"n": n, "sum": ssum, "gross_sum": gsum}
        out["lead"][leader] = res
    # ---------------- H-XG-14: passive quotes on the lagging leg, conservative (queue) and optimistic fills
    out["quotes"] = {}
    for leader in SYMS:
        lag_sym = SYMS[1] if leader == SYMS[0] else SYMS[0]
        tr = inp[f"tr_{lag_sym}"]
        if tr is None or tr.height == 0:
            continue
        tT, tP, tS = tr["T"].to_numpy(), tr["price"].to_numpy(), tr["size"].to_numpy()
        tSell = (tr["side"].str.slice(0, 1) == "S").to_numpy()
        tL, bL, aL, bzL, azL, mL = tob[lag_sym]
        lL = lgrid[leader]
        r1 = np.full(len(secs), np.nan)
        r1[1:] = 1e4 * (lL[1:] - lL[:-1])
        idx = np.flatnonzero(ok & np.isfinite(r1) & (np.abs(r1) >= 1.0))
        acc = {m: {"n": 0, **{f"s{h // 1000}": 0.0 for h in HORIZONS}, **{f"c{h // 1000}": 0 for h in HORIZONS}} for m in ("cons", "opt")}
        busy, posted = -1, 0
        for i in idx:
            t_post = (int(secs[i]) + 1) * 1000 + LAT_MS
            if t_post <= busy:
                continue
            side = 1 if r1[i] > 0 else -1
            j = np.searchsorted(tL, t_post, side="right") - 1
            if j < 0:
                continue
            posted += 1
            px = bL[j] if side > 0 else aL[j]
            queue = bzL[j] if side > 0 else azL[j]
            mysz = 1000.0 / px
            a_ = np.searchsorted(tT, t_post, side="right")
            b_ = np.searchsorted(tT, t_post + 10_000, side="right")
            fill_c = fill_o = None
            vol_at = 0.0
            for q in range(a_, b_):
                hit = tSell[q] if side > 0 else not tSell[q]
                if not hit:
                    continue
                through = tP[q] < px if side > 0 else tP[q] > px
                at_px = tP[q] == px
                if fill_o is None and (through or at_px):
                    fill_o = tT[q]
                if through:
                    fill_c = tT[q]
                    break
                if at_px:
                    vol_at += tS[q]
                    if vol_at > queue + mysz:
                        fill_c = tT[q]
                        break
            busy = t_post + 10_000
            for m, ft in (("cons", fill_c), ("opt", fill_o)):
                if ft is None:
                    continue
                acc[m]["n"] += 1
                for h in HORIZONS:
                    k2 = np.searchsorted(tL, ft + h, side="right") - 1
                    if k2 >= 0 and np.isfinite(mL[k2]):
                        acc[m][f"s{h // 1000}"] += side * 1e4 * math.log(mL[k2] / px)
                        acc[m][f"c{h // 1000}"] += 1
            if fill_c is not None:
                busy = max(busy, fill_c + 60_000)
        acc["signals"], acc["posted"] = int(len(idx)), posted
        out["quotes"][leader] = acc
    # ---------------- H-XG-15: executable crossings vs the trailing 60-min median of mid s1 (1 s grid)
    s_mid = 1e4 * (lt_ - lx)
    m60 = pl.Series(np.where(ok, s_mid, np.nan)).fill_nan(None).shift(1).rolling_median(3600, min_samples=600).to_numpy()
    m60 = np.asarray(m60, dtype=float)
    s_sell = 1e4 * np.log(bt / ax)   # sell XAUT at its bid, buy XAU at its ask
    s_buy = 1e4 * np.log(at / bx)    # buy XAUT at its ask, sell XAU at its bid
    x = np.fmax(s_sell - m60, m60 - s_buy)
    xs_ok = ok & np.isfinite(x)
    out["x_quantiles"] = [float(np.quantile(x[xs_ok], q)) for q in (0.5, 0.9, 0.99, 0.999, 1.0)] if xs_ok.any() else None
    out["cross"] = {}
    for nm, hurdle in (("taker_rt", H_TAKER), ("maker_exit_primary", H_MAKER_EXIT["primary"]),
                       ("maker_exit_registered", H_MAKER_EXIT["registered"])):
        net = x - hurdle
        eps = runs(xs_ok & (net > 0))
        e2 = [(a, b) for a, b in eps if b - a >= 2]
        e22 = [(a, b) for a, b in eps if b - a >= 22]
        out["cross"][nm] = {"f_d": float(sum(b - a for a, b in e2) / max(1, int(ok.sum()))),
                            "f_d_21s": float(sum(b - a for a, b in e22) / max(1, int(ok.sum()))),
                            "episodes": len(e2), "episodes_any": len(eps),
                            "net_max": [float(np.nanmax(net[a:b])) for a, b in e2]}
    # ---------------- H-XG-16: convergence trades at $1k / $5k / $20k walking the book
    GX, GT = inp["grid_XAUUSDT"], inp["grid_XAUTUSDT"]
    out["conv"] = {}
    if GX is not None and GT is not None:
        def align(G):
            gs = G["sec"].to_numpy()
            j = np.clip(np.searchsorted(gs, secs), 0, len(gs) - 1)
            good = gs[j] == secs
            return {c: np.where(good, G[c].to_numpy().astype(float)[j], np.nan) for c in G.columns if c[:2] in ("sb", "sa")}
        gX, gT = align(GX), align(GT)
        fXt, fXr = fund["XAUUSDT"]
        fTt, fTr = fund["XAUTUSDT"]

        def fund_bp(side, t0, t1):  # long the spread = long XAUT (pays fT) + short XAU (receives fX)
            kX = (fXt > t0) & (fXt <= t1)
            kT = (fTt > t0) & (fTt <= t1)
            return side * (float(fXr[kX].sum()) - float(fTr[kT].sum()))

        for S in SIZES:
            sbT, saT, sbX, saX = gT[f"sb{S}"], gT[f"sa{S}"], gX[f"sb{S}"], gX[f"sa{S}"]
            sellT = s_sell - sbT - saX
            buyT = s_buy + saT + sbX
            xsz = np.fmax(sellT - m60, m60 - buyT) - H_TAKER
            fin = ok & np.isfinite(xsz)
            eps = [(a, b) for a, b in runs(fin & (xsz > 0)) if b - a >= 2]
            res = {"episodes": len(eps), "not_exec_share": float(1 - fin[ok].mean()) if ok.any() else None}
            for dname, lag_pts in (("d1.32", 3), ("d21.2", 23)):
                trades, busy = [], -1
                for a, b in eps:
                    i_in = a + lag_pts
                    if i_in <= busy or i_in >= len(secs) - 61:
                        continue
                    short = (sellT[a] - m60[a]) >= (m60[a] - buyT[a])
                    side = -1 if short else 1
                    if short:
                        pT_in, pX_in = bt[i_in] * math.exp(-sbT[i_in] / 1e4), ax[i_in] * math.exp(saX[i_in] / 1e4)
                    else:
                        pT_in, pX_in = at[i_in] * math.exp(saT[i_in] / 1e4), bx[i_in] * math.exp(-sbX[i_in] / 1e4)
                    if not (np.isfinite(pT_in) and np.isfinite(pX_in)):
                        continue
                    m_in = m60[a]
                    stop = min(len(secs) - 62, i_in + 3600)
                    i_out = stop
                    for u in range(i_in + 1, stop + 1):
                        if np.isfinite(s_mid[u]) and side * (s_mid[u] - m_in) >= 0:
                            i_out = u
                            break
                    w = i_out + 60
                    if side > 0:   # exit: sell XAUT at its ask, buy XAU at its bid (quote-through within 60 s), else taker
                        limT, limX = at[i_out], bx[i_out]
                        mkT = bool(np.nanmax(bt[i_out + 1:w + 1]) > limT)
                        mkX = bool(np.nanmin(ax[i_out + 1:w + 1]) < limX)
                        pT_out = limT if mkT else bt[w] * math.exp(-sbT[w] / 1e4)
                        pX_out = limX if mkX else ax[w] * math.exp(saX[w] / 1e4)
                    else:
                        limT, limX = bt[i_out], ax[i_out]
                        mkT = bool(np.nanmin(at[i_out + 1:w + 1]) < limT)
                        mkX = bool(np.nanmax(bx[i_out + 1:w + 1]) > limX)
                        pT_out = limT if mkT else at[w] * math.exp(saT[w] / 1e4)
                        pX_out = limX if mkX else bx[w] * math.exp(-sbX[w] / 1e4)
                    if not (np.isfinite(pT_out) and np.isfinite(pX_out)):
                        continue
                    gross = side * (1e4 * math.log(pT_out / pT_in) - 1e4 * math.log(pX_out / pX_in))
                    fd = fund_bp(side, int(secs[i_in]) * 1000, int(secs[w if not (mkT and mkX) else i_out]) * 1000)
                    rec = {"t": int(secs[a]), "side": side, "gross": gross, "fund": fd, "hold_s": int(i_out - i_in),
                           "maker_exit": [mkT, mkX], "x_at_detect": float(xsz[a])}
                    for c, f in FEES.items():
                        fees = f["taker"]["XAUTUSDT"] + f["taker"]["XAUUSDT"]
                        fees += f["maker"]["XAUTUSDT"] if mkT else f["taker"]["XAUTUSDT"]
                        fees += f["maker"]["XAUUSDT"] if mkX else f["taker"]["XAUUSDT"]
                        rec[f"net_{c}"] = gross + fd - fees
                    trades.append(rec)
                    busy = w
                res[dname] = trades
            out["conv"][S] = res
    return out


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


def available_days() -> list[str]:
    days = set()
    for root in (TICKS / "tob" / "XAUTUSDT", XT_HIST / "book" / "XAUTUSDT"):
        if root.exists():
            days |= {p.stem for p in root.glob("*.parquet")}
    return sorted(d for d in days if (TICKS / "grid" / "XAUTUSDT" / f"{d}.parquet").exists() or True)


def cmd_days(a) -> int:
    fund = funding_bp()
    days = a.days or available_days()
    path = OUT / "stage2_days.jsonl"
    done = set()
    if path.exists() and not a.force:
        done = {json.loads(line)["label"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    for d in days:
        if d in done:
            continue
        r = analyse(hist_inputs(d), fund)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, default=_js) + "\n")
        v = (r.get("vecm") or {}).get("is_mid")
        log(f"{d} {r['segment']} sess {r['session_secs']} {r.get('skip', '')} IS(XAU) {v if v is None else round(v, 3)} "
            f"x_max {(r.get('x_quantiles') or [None] * 5)[-1]}")
        gc.collect()
    return 0


def cmd_forward(a) -> int:
    t0 = int(datetime.fromisoformat(a.start.replace("Z", "+00:00")).timestamp() * 1000)
    t1 = int(datetime.fromisoformat(a.end.replace("Z", "+00:00")).timestamp() * 1000) if a.end else (int(datetime.now(UTC).timestamp()) // 60 * 60 - 120) * 1000
    r = analyse(live_inputs(t0, t1), funding_bp(), min_session_h=0.5)
    (OUT / "stage2_forward.json").write_text(json.dumps(r, default=_js))
    log(f"forward {r['label']} sess {r['session_secs']} {r.get('skip', '')}")
    return 0


# ------------------------------------------------------------------------------------------------------------ pooling
B = 2000


def _boot_idx(n: int, b: int = B, seed: int = xg.SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def hy_pool(rows: list[dict]) -> dict:
    if not rows:
        return {"days": 0}
    num = np.array([r["hy"]["num"] for r in rows])
    sxx = np.array([r["hy"]["sxx"] for r in rows])
    syy = np.array([r["hy"]["syy"] for r in rows])
    curve = num.sum(0) / math.sqrt(sxx.sum() * syy.sum())
    peak = int(LAGS[int(np.argmax(curve))])
    bi = _boot_idx(len(rows))
    bpk = np.array([LAGS[int(np.argmax(num[ix].sum(0) / math.sqrt(sxx[ix].sum() * syy[ix].sum())))] for ix in bi])
    pos = float(curve[LAGS > 0].sum() - curve[LAGS < 0].sum())
    bpos = np.array([(num[ix].sum(0)[LAGS > 0].sum() - num[ix].sum(0)[LAGS < 0].sum()) / math.sqrt(sxx[ix].sum() * syy[ix].sum()) for ix in bi])
    at = {int(k): float(curve[np.searchsorted(LAGS, k)]) for k in (-2000, -1000, -500, -200, -100, 0, 100, 200, 500, 1000, 2000)}
    return {"days": len(rows), "peak_lag_ms": peak, "peak_corr": float(curve.max()), "peak_lo95": float(np.quantile(bpk, 0.05)),
            "peak_hi95": float(np.quantile(bpk, 0.95)), "p_peak_gt0": float((1 + (bpk <= 0).sum()) / (B + 1)),
            "p_peak_lt0": float((1 + (bpk >= 0).sum()) / (B + 1)), "asym_pos_minus_neg": pos,
            "asym_lo95": float(np.quantile(bpos, 0.05)), "asym_hi95": float(np.quantile(bpos, 0.95)), "corr_at_lag_ms": at,
            "share_corr_beyond_1320ms": float(curve[np.abs(LAGS) > 1320].clip(0).sum() / curve.clip(0).sum())}


def is_pool(rows: list[dict]) -> dict:
    v = [r["vecm"] for r in rows if isinstance(r.get("vecm"), dict) and "is_mid" in r["vecm"]]
    if not v:
        return {"days": 0}
    mid = np.array([x["is_mid"] for x in v])
    gg = np.array([x["gg"] for x in v if x.get("gg") is not None])
    bm = mid[_boot_idx(len(mid))].mean(1)
    return {"days": len(mid), "is_mid_mean": float(mid.mean()), "is_lo_mean": float(np.mean([x["is_lo"] for x in v])),
            "is_hi_mean": float(np.mean([x["is_hi"] for x in v])), "lo95": float(np.quantile(bm, 0.05)),
            "hi95": float(np.quantile(bm, 0.95)), "p_gt05": float((1 + (bm <= 0.5).sum()) / (B + 1)),
            "p_lt05": float((1 + (bm >= 0.5).sum()) / (B + 1)), "gg_mean": float(gg.mean()) if len(gg) else None,
            "lags_median": float(np.median([x["lags"] for x in v]))}


def ratio_cell(sums: np.ndarray, ns: np.ndarray, null: float = 0.0) -> dict:
    sums, ns = np.asarray(sums, float), np.asarray(ns, float)
    k = ns > 0
    if not k.any():
        return {"n": 0}
    r = xg.cluster_boot_ratio(sums[k], ns[k], np.arange(int(k.sum())), B=4000, null=null)
    return {"n": int(ns.sum()), "days": int(k.sum()), "mean": r["ratio"], "lo95": r["lo95"], "hi95": r["hi95"],
            "p_gt": r["p_gt"], "p_lt": r["p_lt"]}


def aggregate() -> dict:
    rows = [json.loads(line) for line in (OUT / "stage2_days.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    use = [r for r in rows if "skip" not in r]
    seg = {s: [r for r in use if r["segment"] == s] for s in ("llm_in_sample", "clean_holdout")}
    R = {"days": {s: [r["label"] for r in v] for s, v in seg.items()},
         "skipped": [(r["label"], r["skip"]) for r in rows if "skip" in r]}
    R["h12"] = {s: {"hy": hy_pool(v), "is": is_pool(v),
                    "spread_bp_median": {k: float(np.median([r["spread_bp_median"][k] for r in v])) for k in SYMS} if v else None}
                for s, v in seg.items()}
    ins_is = R["h12"]["llm_in_sample"]["is"].get("is_mid_mean")
    leader = "XAUUSDT" if ins_is is None or ins_is >= 0.5 else "XAUTUSDT"
    lagger = SYMS[1] if leader == SYMS[0] else SYMS[0]
    R["leader"], R["lagger"] = leader, lagger
    R["h13"] = {}
    for s, v in seg.items():
        R["h13"][s] = {}
        for ld in SYMS:
            R["h13"][s][ld] = {}
            for var in LEAD_VARIANTS:
                k = vkey(var)
                sums = np.array([r["lead"][ld][k]["sum"] for r in v])
                ns = np.array([r["lead"][ld][k]["n"] for r in v])
                gs = np.array([r["lead"][ld][k]["gross_sum"] for r in v])
                c = ratio_cell(sums, ns)
                c["gross_mean"] = float(gs.sum() / max(1, ns.sum()))
                R["h13"][s][ld][k] = c
    R["h14"] = {}
    for s, v in seg.items():
        R["h14"][s] = {}
        for ld in SYMS:
            lg = SYMS[1] if ld == SYMS[0] else SYMS[0]
            R["h14"][s][ld] = {"lagger": lg, "signals": int(sum(r["quotes"].get(ld, {}).get("signals", 0) for r in v)),
                               "posted": int(sum(r["quotes"].get(ld, {}).get("posted", 0) for r in v))}
            for m in ("cons", "opt"):
                R["h14"][s][ld][m] = {}
                for h in HORIZONS:
                    hs = h // 1000
                    sums = np.array([r["quotes"].get(ld, {}).get(m, {}).get(f"s{hs}", 0.0) for r in v])
                    ns = np.array([r["quotes"].get(ld, {}).get(m, {}).get(f"c{hs}", 0) for r in v])
                    c = ratio_cell(sums, ns)  # gross markout (bp), before maker fees
                    c["fills"] = int(sum(r["quotes"].get(ld, {}).get(m, {}).get("n", 0) for r in v))
                    for case, f in FEES.items():
                        fee_rt = 2 * f["maker"][lg]
                        c[f"net_{case}"] = c.get("mean", float("nan")) - fee_rt if c.get("n") else None
                        cc = ratio_cell(sums, ns, null=fee_rt) if c.get("n") else {}
                        c[f"p_net_gt0_{case}"] = cc.get("p_gt")
                        c[f"p_net_lt0_{case}"] = cc.get("p_lt")
                    for fee in (0.0, 1.0, 2.0):
                        c[f"survives_maker_{fee:g}bp"] = bool(c.get("n") and c["lo95"] > 2 * fee)
                    R["h14"][s][ld][m][f"{hs}s"] = c
    R["h15"] = {}
    from scipy import stats
    for s, v in seg.items():
        R["h15"][s] = {}
        for nm in ("taker_rt", "maker_exit_primary", "maker_exit_registered"):
            fd = np.array([r["cross"][nm]["f_d"] for r in v])
            fd21 = np.array([r["cross"][nm]["f_d_21s"] for r in v])
            nets = [x for r in v for x in r["cross"][nm]["net_max"]]
            d = fd - 0.001
            try:
                p = float(stats.wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                p = 1.0
            R["h15"][s][nm] = {"days": len(fd), "f_d_mean": float(fd.mean()) if len(fd) else None,
                               "f_d_max": float(fd.max()) if len(fd) else None, "f_d_21s_mean": float(fd21.mean()) if len(fd21) else None,
                               "days_with_episode": int((fd > 0).sum()), "episodes": int(sum(r["cross"][nm]["episodes"] for r in v)),
                               "episodes_any_length": int(sum(r["cross"][nm]["episodes_any"] for r in v)),
                               "median_net_bp": float(np.median(nets)) if nets else None, "p_wilcoxon": p,
                               "all_days_below_1e-4": bool(len(fd) and (fd < 1e-4).all())}
        R["h15"][s]["x_quantiles_median_day"] = [float(np.median([r["x_quantiles"][i] for r in v if r.get("x_quantiles")]))
                                                 for i in range(5)] if v else None
        R["h15"][s]["x_max_over_days"] = float(max(r["x_quantiles"][-1] for r in v if r.get("x_quantiles"))) if v else None
    R["h16"] = {}
    for s, v in seg.items():
        R["h16"][s] = {}
        for S in SIZES:
            R["h16"][s][S] = {"episodes": int(sum(r["conv"].get(S, {}).get("episodes", 0) for r in v)),
                              "not_exec_share_mean": float(np.mean([r["conv"][S]["not_exec_share"] for r in v if r["conv"].get(S)])) if v else None}
            for dname in ("d1.32", "d21.2"):
                tr = [(i, t) for i, r in enumerate(v) for t in r["conv"].get(S, {}).get(dname, [])]
                for case in FEES:
                    net = np.array([t[f"net_{case}"] for _, t in tr])
                    cl = np.array([i for i, _ in tr])
                    c = xg.cluster_boot_mean(net, cl)
                    if len(tr):
                        c["gross_mean"] = float(np.mean([t["gross"] for _, t in tr]))
                        c["hold_s_median"] = float(np.median([t["hold_s"] for _, t in tr]))
                        c["maker_exit_share"] = float(np.mean([sum(t["maker_exit"]) / 2 for _, t in tr]))
                    R["h16"][s][S][f"{dname}_{case}"] = c
    fw = OUT / "stage2_forward.json"
    if fw.exists():
        R["forward"] = summarize_forward(json.loads(fw.read_text(encoding="utf-8")))
    (OUT / "stage2.json").write_text(json.dumps(R, indent=1, default=_js))
    log("wrote stage2.json")
    return 0


def summarize_forward(r: dict) -> dict:
    if "skip" in r:
        return {"label": r["label"], "skip": r["skip"], "session_secs": r["session_secs"]}
    out = {"label": r["label"], "session_secs": r["session_secs"], "clock": r["clock"], "hy": hy_pool([r]), "vecm": r.get("vecm"),
           "spread_bp_median": r.get("spread_bp_median"), "x_quantiles": r.get("x_quantiles"),
           "cross": {k: {kk: vv for kk, vv in c.items() if kk != "net_max"} for k, c in r["cross"].items()}}
    out["lead"] = {ld: r["lead"][ld][vkey(LEAD_VARIANTS[0])] for ld in SYMS}
    out["quotes"] = {ld: {m: {"n": q[m]["n"], "m5": (q[m]["s5"] / q[m]["c5"]) if q[m]["c5"] else None} for m in ("cons", "opt")}
                     for ld, q in r.get("quotes", {}).items()}
    out["conv"] = {S: {"episodes": c.get("episodes"), "trades": len(c.get("d1.32", [])),
                       "net_primary_mean": float(np.mean([t["net_primary"] for t in c.get("d1.32", [])])) if c.get("d1.32") else None}
                   for S, c in r.get("conv", {}).items()}
    return out


# ------------------------------------------------------------------------------------------------------------ cells
def _ok(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def cells_stage2(R: dict) -> dict[str, dict]:
    data = ("Bybit public archives (quote-saver ob200 + public.bybit.com trades) for XAUUSDT / XAUTUSDT, compacted per day in "
            "data/research/xg/ticks (11-16..27 top of book from data/research/xt/bybit_hist); 1 s grid; costs primary = "
            "config/fees.yaml (XAU maker 0 / taker 2.75, XAUT 2 / 5.5), sensitivity maker 2 / 2")
    out: dict[str, dict] = {}
    c, i = R["h12"]["clean_holdout"], R["h12"]["llm_in_sample"]
    hc, hi, ic, ii = c["hy"], i["hy"], c["is"], i["is"]
    p = max(hc.get("p_peak_gt0", 1), ic.get("p_gt05", 1)) if hc.get("days") and ic.get("days") else None
    ins_pts = (hi.get("peak_lag_ms", 0) > 0) and (ii.get("is_mid_mean", 0) > 0.5)
    contra = bool(hc.get("days")) and (hc.get("peak_hi95", 1) < 0 or ic.get("hi95", 1) < 0.5)
    ins_v = ("contradicts" if (hi.get("peak_hi95", 1) < 0 or ii.get("hi95", 1) < 0.5) else
             "supports" if (hi.get("p_peak_gt0", 1) < 0.05 and ii.get("p_gt05", 1) < 0.05) else "inconclusive") if hi.get("days") else "inconclusive"
    out["H-XG-12"] = {"p": p, "cond": ins_pts, "contra": contra, "has_ins": True, "data": data,
                      "ins": (ins_v, f"in-sample HY peak {hi.get('peak_lag_ms')} ms [{hi.get('peak_lo95')}, {hi.get('peak_hi95')}], IS(XAU) {ii.get('is_mid_mean')}"),
                      "why": f"clean HY peak {hc.get('peak_lag_ms')} ms [{hc.get('peak_lo95')}, {hc.get('peak_hi95')}] (corr {hc.get('peak_corr', 0):.3f}), "
                             f"IS(XAU) mid {ic.get('is_mid_mean', float('nan')):.3f} [{ic.get('lo95', float('nan')):.3f}, {ic.get('hi95', float('nan')):.3f}], "
                             f"{hc.get('days')} days; in-sample peak {hi.get('peak_lag_ms')} ms, IS {ii.get('is_mid_mean', float('nan')):.3f}",
                      "metrics": R["h12"]}
    ld, lg = R["leader"], R["lagger"]
    pk = vkey(LEAD_VARIANTS[0])
    c13, i13 = R["h13"]["clean_holdout"][ld][pk], R["h13"]["llm_in_sample"][ld][pk]
    out["H-XG-13"] = _trade_like(c13, i13, 30, data, f"leader {ld}, lagger {lg}; primary 1.32 s / 3 bp / 30 s",
                                 {"leader": ld, "primary": pk, "all": R["h13"]})
    c14, i14 = R["h14"]["clean_holdout"][ld]["cons"]["5s"], R["h14"]["llm_in_sample"][ld]["cons"]["5s"]
    fee_rt = 2 * FEES["primary"]["maker"][lg]
    c14n = {"n": c14.get("fills", 0), "mean": c14.get("net_primary"), "lo95": (c14.get("lo95") - fee_rt) if c14.get("n") else None,
            "hi95": (c14.get("hi95") - fee_rt) if c14.get("n") else None, "p_gt0": c14.get("p_net_gt0_primary"), "p_lt0": c14.get("p_net_lt0_primary")}
    i14n = {"n": i14.get("fills", 0), "mean": i14.get("net_primary"), "p_gt0": i14.get("p_net_gt0_primary"), "p_lt0": i14.get("p_net_lt0_primary")}
    out["H-XG-14"] = _trade_like(c14n, i14n, 100, data,
                                 f"lagger {lg}, conservative fills, markout 5 s minus {fee_rt:g} bp maker round trip (registered 2 bp case: net "
                                 f"{c14.get('net_registered')})", {"leader": ld, "all": R["h14"]})
    c15, i15 = R["h15"]["clean_holdout"]["taker_rt"], R["h15"]["llm_in_sample"]["taker_rt"]
    out["H-XG-15"] = {"p": c15["p_wilcoxon"] if c15["days"] else None,
                      "cond": bool(c15["days"]) and (c15["median_net_bp"] or 0) >= 1 and (i15["f_d_mean"] or 0) > 0.001,
                      "contra": bool(c15["days"]) and c15["all_days_below_1e-4"], "has_ins": True, "data": data,
                      "ins": ("contradicts" if i15["all_days_below_1e-4"] else "supports" if i15["p_wilcoxon"] < 0.05 and (i15["median_net_bp"] or 0) >= 1 else "inconclusive",
                              f"in-sample f_d mean {i15['f_d_mean']}, episodes {i15['episodes']}"),
                      "why": f"clean f_d mean {c15['f_d_mean']:.2e} (max {c15['f_d_max']:.2e}), {c15['episodes']} episodes > 1.32 s on {c15['days_with_episode']}/{c15['days']} days, "
                             f"median net {c15['median_net_bp']}; in-sample f_d {i15['f_d_mean']:.2e}, {i15['episodes']} episodes",
                      "metrics": R["h15"]}
    for S in SIZES:
        cs, is_ = R["h16"]["clean_holdout"][S]["d1.32_primary"], R["h16"]["llm_in_sample"][S]["d1.32_primary"]
        out[f"H-XG-16:{S}"] = _trade_like(cs, is_, 30, data, f"size ${S}, episodes {R['h16']['clean_holdout'][S]['episodes']}",
                                          {"size": S, "clean": R["h16"]["clean_holdout"][S], "in_sample": R["h16"]["llm_in_sample"][S]})
    return out


def _trade_like(c: dict, i: dict, n_min: int, data: str, label: str, metrics: dict) -> dict:
    n, ni = c.get("n", 0) or 0, i.get("n", 0) or 0
    p = c.get("p_gt0", c.get("p_gt")) if n else None
    pl_ = c.get("p_lt0", c.get("p_lt"))
    ip, ipl = i.get("p_gt0", i.get("p_gt")), i.get("p_lt0", i.get("p_lt"))
    ins_v = ("inconclusive", f"in-sample n={ni}")
    if ni:
        ins_v = ("contradicts" if _ok(ipl) and ipl < 0.05 else "supports" if _ok(ip) and ip < 0.05 else "inconclusive",
                 f"in-sample n={ni} mean={i.get('mean')}")
    return {"p": p, "cond": n >= n_min and _ok(i.get("mean")) and i["mean"] > 0,
            "contra": n >= n_min and _ok(pl_) and pl_ < 0.05, "has_ins": True, "data": data, "ins": ins_v,
            "why": f"{label}: clean n={n} mean={_f(c.get('mean'))} [{_f(c.get('lo95'))}, {_f(c.get('hi95'))}] bp; in-sample n={ni} mean={_f(i.get('mean'))}",
            "metrics": metrics}


def _f(x, nd=2):
    return f"{x:.{nd}f}" if _ok(x) else "-"


# ------------------------------------------------------------------------------------------------------------ A2 break-even
def cmd_breakeven(_a) -> int:
    """H-XG-2 primary rule re-simulated on XAUUSDT / XAUTUSDT 1 m klines only; trades do not depend on fees, so the net is
    linear in the maker fee: break-even per maker fill, same on both legs, and for XAUUSDT with XAUTUSDT fixed at 2.0."""
    def kl(name):
        return pl.read_parquet(REST / f"{name}.parquet", columns=["ts", "h", "l", "c", "turnover"])
    X, T = kl("XAUUSDT_last"), kl("XAUTUSDT_last")
    lo = int(X["ts"].min())
    hi = int(min(X["ts"].max(), T["ts"].max()))
    n = (hi - lo) // 60_000 + 1
    ts = np.arange(lo, hi + 1, 60_000, dtype=np.int64)

    def grid(df):
        df = df.filter((pl.col("ts") >= lo) & (pl.col("ts") <= hi))
        idx = ((df["ts"].to_numpy() - lo) // 60_000).astype(int)
        c = np.full(n, np.nan)
        c[idx] = df["c"].to_numpy()
        pos = np.where(np.isfinite(c), np.arange(n), -1)
        np.maximum.accumulate(pos, out=pos)
        cf = np.where(pos >= 0, c[np.maximum(pos, 0)], np.nan)
        h = cf.copy()
        lw = cf.copy()
        h[idx], lw[idx] = df["h"].to_numpy(), df["l"].to_numpy()
        to = np.zeros(n)
        to[idx] = df["turnover"].to_numpy()
        return cf, h, lw, to
    cX, hX, lX, toX = grid(X)
    cT, hT, lT, toT = grid(T)
    A, Bl = xg.Leg("XAUTUSDT", hT, lT, cT), xg.Leg("XAUUSDT", hX, lX, cX)
    valid = (toX > 0) & (toT > 0) & xg.gold_open(ts)
    fund = {s: dict(zip(*[pl.read_parquet(REST / f"{s}_funding.parquet")[c].to_list() for c in ("ts", "rate")], strict=True)) for s in SYMS}
    tr = xg.simulate_spread_rule(ts, A, Bl, valid, hurdle=12.25, fundA=fund["XAUTUSDT"], fundB=fund["XAUUSDT"],
                                 maker_ov={"XAUUSDT": 0.0, "XAUTUSDT": 0.0})
    out = {}
    seg = xg.segment_of(np.array([ts[t.t_sig] for t in tr]))
    for s in ("llm_in_sample", "clean_holdout"):
        k = [t for t, sg in zip(tr, seg, strict=True) if sg == s]
        if not k:
            continue
        g = np.mean([t.gross + t.fund for t in k])
        taker = np.mean([t.fees for t in k])  # maker fills cost 0 here
        nmX = np.mean([t.makers_in[1] + t.makers_out[1] for t in k])
        nmT = np.mean([t.makers_in[0] + t.makers_out[0] for t in k])
        out[s] = {"trades": len(k), "gross_plus_funding": g, "taker_cost": taker, "maker_fills_XAU": nmX, "maker_fills_XAUT": nmT,
                  "net_at_maker_0_0": g - taker, "net_at_maker_0_2": g - taker - 2 * nmT, "net_at_maker_2_2": g - taker - 2 * (nmX + nmT),
                  "breakeven_maker_same_both_legs_bp": (g - taker) / (nmX + nmT),
                  "breakeven_maker_XAU_with_XAUT_at_2bp": (g - taker - 2 * nmT) / nmX if nmX else None,
                  "breakeven_maker_XAUT_with_XAU_at_0bp": (g - taker) / nmT if nmT else None}
    (OUT / "a2_breakeven.json").write_text(json.dumps(out, indent=1, default=_js))
    print(json.dumps(out, indent=1, default=_js))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("days")
    d.add_argument("--days", nargs="*")
    d.add_argument("--force", action="store_true")
    f = sub.add_parser("forward")
    f.add_argument("--start", required=True)
    f.add_argument("--end")
    sub.add_parser("aggregate")
    sub.add_parser("breakeven")
    a = ap.parse_args()
    return {"days": cmd_days, "forward": cmd_forward, "aggregate": lambda _: aggregate(), "breakeven": cmd_breakeven}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
