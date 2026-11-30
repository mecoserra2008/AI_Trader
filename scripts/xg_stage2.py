"""XG stage 2: tick-level H-XG-12..16 on the compacted archives (data/research/xg/ticks; days 11-16..27 top of book from
data/research/xt/bybit_hist) and the live recorder (data/research/xt/live, forward). Writes data/research/xg/stage2.json.
Registered design: research/hypotheses_pending/XG.yaml. Session = gold calendar (New York time); everything point in time.

    python scripts/xg_stage2.py run [--days ...]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import UTC, datetime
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
from ai_trader.research.xt import hy_xcorr  # noqa: E402,F401

TICKS = ROOT / "data" / "research" / "xg" / "ticks"
XT_HIST = ROOT / "data" / "research" / "xt" / "bybit_hist"
LIVE = ROOT / "data" / "research" / "xt" / "live"
OUT = ROOT / "data" / "research" / "xg"
LAT_MS = 1320
LAT2_MS = 21200
LAGS = list(range(-10_000, 10_001, 100))
TAKER = {"XAUUSDT": 2.75, "XAUTUSDT": 5.5}


def log(msg: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S} {msg}", flush=True)


def load_tob(sym: str, day: str) -> pl.DataFrame | None:
    for p in (TICKS / "tob" / sym / f"{day}.parquet", XT_HIST / "book" / sym / f"{day}.parquet"):
        if p.exists():
            return pl.read_parquet(p, columns=["ts", "bid", "bid_sz", "ask", "ask_sz"]).sort("ts")
    return None


def load_grid(sym: str, day: str) -> pl.DataFrame | None:
    p = TICKS / "grid" / sym / f"{day}.parquet"
    return pl.read_parquet(p).sort("sec") if p.exists() else None


def load_trades(sym: str, day: str) -> pl.DataFrame | None:
    for p in (TICKS / "trades" / sym / f"{day}.parquet", XT_HIST / "trades" / sym / f"{day}.parquet"):
        if p.exists():
            return pl.read_parquet(p).sort("T")
    return None


def asof(t_src: np.ndarray, v: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    j = np.searchsorted(t_src, t_q, side="right") - 1
    out = np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan)
    return out


def hy_parts(ta, pa, tb, pb, lags):
    """Per-day HY numerators and the two sums of squares, so days can be pooled / bootstrapped."""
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
    """Bivariate VECM with cointegrating vector [1, -1]; lags by BIC <= maxlag. Hasbrouck IS bounds (both Cholesky
    orderings) and the Gonzalo-Granger share, for leg 1."""
    y = np.column_stack([p1, p2]) * 1e4
    dy = np.diff(y, axis=0)
    z = (y[:-1, 0] - y[:-1, 1])
    best = None
    for L in range(1, maxlag + 1):
        Y = dy[L:]
        X = [np.ones(len(Y)), z[L:]]
        for k in range(1, L + 1):
            X += [dy[L - k:-k, 0], dy[L - k:-k, 1]]
        X = np.column_stack(X)
        B, *_ = np.linalg.lstsq(X, Y, rcond=None)
        E = Y - X @ B
        S = E.T @ E / len(Y)
        bic = math.log(np.linalg.det(S)) + X.shape[1] * 2 * math.log(len(Y)) / len(Y)
        if best is None or bic < best[0]:
            best = (bic, L, B, S)
    _, L, B, S = best
    alpha = B[1]
    G = np.eye(2)
    for k in range(L):
        G -= B[2 + 2 * k: 4 + 2 * k].T
    a_perp = np.array([alpha[1], -alpha[0]])
    b_perp = np.array([1.0, 1.0])
    Xi = np.outer(b_perp, a_perp) / float(a_perp @ G @ b_perp)
    psi = Xi[0]
    out = {"lags": L, "alpha": alpha.tolist()}
    tot = float(psi @ S @ psi)
    shares = []
    for order in ((0, 1), (1, 0)):
        P = np.eye(2)[list(order)]
        F = np.linalg.cholesky(P @ S @ P.T)
        comp = (psi @ P.T @ F) ** 2 / tot
        shares.append(float(comp[order.index(0)]))
    out["is_lo"], out["is_hi"] = min(shares), max(shares)
    out["is_mid"] = (out["is_lo"] + out["is_hi"]) / 2
    out["gg"] = float(a_perp[0] / a_perp.sum()) if a_perp.sum() != 0 else float("nan")
    return out


def grid_mid(tob: pl.DataFrame, secs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = tob["ts"].to_numpy()
    end = (secs + 1) * 1000 - 1
    b = asof(t, tob["bid"].to_numpy(), end)
    a = asof(t, tob["ask"].to_numpy(), end)
    return b, a, (a + b) / 2


def day_session(day: str) -> tuple[np.ndarray, np.ndarray]:
    d0 = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())
    secs = np.arange(d0, d0 + 86400, dtype=np.int64)
    minute = (secs // 60) * 60_000
    return secs, xg.gold_open(minute)


def analyse_day(day: str) -> dict | None:
    X, T = load_tob("XAUUSDT", day), load_tob("XAUTUSDT", day)
    if X is None or T is None or X.height < 1000 or T.height < 1000:
        return None
    secs, sess = day_session(day)
    out = {"day": day, "segment": str(xg.segment_of(secs[0] * 1000)), "session_secs": int(sess.sum())}
    if sess.sum() < 4 * 3600:
        out["skip"] = "< 4 h of session"
        return out
    # ---------------- D: HY on event-time mids, session only
    tx, mx = X["ts"].to_numpy(), ((X["bid"] + X["ask"]) / 2).to_numpy()
    tt, mt = T["ts"].to_numpy(), ((T["bid"] + T["ask"]) / 2).to_numpy()
    kx = xg.gold_open((tx // 60_000) * 60_000)
    kt = xg.gold_open((tt // 60_000) * 60_000)
    # keep changes of the mid only
    def mid_changes(t, m, k):
        t, m = t[k], m[k]
        ch = np.concatenate([[True], m[1:] != m[:-1]])
        return t[ch], m[ch]
    tx1, mx1 = mid_changes(tx, mx, kx)
    tt1, mt1 = mid_changes(tt, mt, kt)
    num, sxx, syy = hy_parts(tx1, mx1, tt1, mt1, LAGS)
    out["hy"] = {"num": num.tolist(), "sxx": sxx, "syy": syy, "n_x": len(tx1), "n_t": len(tt1)}
    # ---------------- 1 s grid
    bx, ax, gx = grid_mid(X, secs)
    bt, at, gt = grid_mid(T, secs)
    ok = sess & np.isfinite(gx) & np.isfinite(gt)
    lx, lt_ = np.log(gx), np.log(gt)
    # VECM IS on the session seconds (contiguous blocks are joined; the few joins are ignored)
    try:
        k = ok
        out["vecm"] = vecm_is(lx[k], lt_[k]) if k.sum() > 3600 else None
    except Exception as e:  # noqa: BLE001
        out["vecm"] = {"error": str(e)}
    # ---------------- H-XG-13: leader XAUUSDT (registered default; confirmed or swapped by the in-sample IS)
    out["lead_trades"] = {}
    for leader in ("XAUUSDT", "XAUTUSDT"):
        lag_sym = "XAUTUSDT" if leader == "XAUUSDT" else "XAUUSDT"
        lL = lx if leader == "XAUUSDT" else lt_
        TL = T if leader == "XAUUSDT" else X
        tL, bL, aL = TL["ts"].to_numpy(), TL["bid"].to_numpy(), TL["ask"].to_numpy()
        res = {}
        for delay in (LAT_MS, LAT2_MS):
            for thr in (3.0, 2.0, 5.0):
                for hold in (30_000, 5_000, 60_000):
                    if (delay, thr, hold) != (LAT_MS, 3.0, 30_000) and not ((delay == LAT_MS) + (thr == 3.0) + (hold == 30_000) >= 2):
                        continue
                    r5 = np.full(len(secs), np.nan)
                    r5[5:] = 1e4 * (lL[5:] - lL[:-5])
                    sig = ok & np.isfinite(r5) & (np.abs(r5) >= thr)
                    idx = np.flatnonzero(sig)
                    nets, last_exit = [], -1
                    for i in idx:
                        t_sig = (secs[i] + 1) * 1000
                        if t_sig <= last_exit:
                            continue
                        side = 1 if r5[i] > 0 else -1
                        t_in, t_out = t_sig + delay, t_sig + delay + hold
                        pin = asof(tL, aL if side > 0 else bL, np.array([t_in]))[0]
                        pout = asof(tL, bL if side > 0 else aL, np.array([t_out]))[0]
                        if not (np.isfinite(pin) and np.isfinite(pout)):
                            continue
                        nets.append(side * 1e4 * math.log(pout / pin) - 2 * TAKER[lag_sym])
                        last_exit = t_out
                    res[f"d{delay}_t{thr}_h{hold // 1000}"] = {"n": len(nets), "sum": float(np.sum(nets)), "mean": float(np.mean(nets)) if nets else None,
                                                              "gross_sum": float(np.sum(nets) + 2 * TAKER[lag_sym] * len(nets))}
        out["lead_trades"][leader] = res
    # ---------------- H-XG-14: passive quotes on the lagger (both leader choices; the registered leader is chosen later)
    out["quotes"] = {}
    for leader in ("XAUUSDT", "XAUTUSDT"):
        lag_sym = "XAUTUSDT" if leader == "XAUUSDT" else "XAUUSDT"
        TL = T if leader == "XAUUSDT" else X
        tr = load_trades(lag_sym, day)
        lL = lx if leader == "XAUUSDT" else lt_
        if tr is None or tr.height == 0:
            continue
        tT, tP, tS, tSide = tr["T"].to_numpy(), tr["price"].to_numpy(), tr["size"].to_numpy(), tr["side"].to_numpy()
        tL, bL, aL, bzL, azL = (TL[c].to_numpy() for c in ("ts", "bid", "ask", "bid_sz", "ask_sz"))
        mL = (bL + aL) / 2
        r1 = np.full(len(secs), np.nan)
        r1[1:] = 1e4 * (lL[1:] - lL[:-1])
        idx = np.flatnonzero(ok & np.isfinite(r1) & (np.abs(r1) >= 1.0))
        rows, busy = [], -1
        for i in idx:
            t_post = (secs[i] + 1) * 1000 + LAT_MS
            if t_post <= busy:
                continue
            side = 1 if r1[i] > 0 else -1
            j = np.searchsorted(tL, t_post, side="right") - 1
            if j < 0:
                continue
            px = bL[j] if side > 0 else aL[j]
            queue = bzL[j] if side > 0 else azL[j]
            mysz = 1000.0 / px
            a_ = np.searchsorted(tT, t_post, side="right")
            b_ = np.searchsorted(tT, t_post + 10_000, side="right")
            fill_t = fill_o = None
            vol_at = 0.0
            for q in range(a_, b_):
                aggr_sell = tSide[q] == "S"
                if side > 0 and aggr_sell:
                    if fill_o is None and tP[q] <= px:
                        fill_o = tT[q]
                    if tP[q] < px:
                        fill_t = tT[q]
                        break
                    if tP[q] == px:
                        vol_at += tS[q]
                        if vol_at > queue + mysz:
                            fill_t = tT[q]
                            break
                if side < 0 and not aggr_sell:
                    if fill_o is None and tP[q] >= px:
                        fill_o = tT[q]
                    if tP[q] > px:
                        fill_t = tT[q]
                        break
                    if tP[q] == px:
                        vol_at += tS[q]
                        if vol_at > queue + mysz:
                            fill_t = tT[q]
                            break
            busy = t_post + 10_000
            rec = {}
            for nm, ft in (("cons", fill_t), ("opt", fill_o)):
                if ft is None:
                    continue
                mk = {}
                for h in (1000, 5000, 30_000, 60_000):
                    mm = asof(tL, mL, np.array([ft + h]))[0]
                    mk[h] = side * 1e4 * math.log(mm / px) if np.isfinite(mm) else np.nan
                rec[nm] = mk
                if nm == "cons":
                    busy = max(busy, ft + 60_000)
            if rec:
                rows.append(rec)
        agg = {}
        for nm in ("cons", "opt"):
            vals = [r[nm] for r in rows if nm in r]
            agg[nm] = {"n": len(vals), **{f"m{h // 1000}": float(np.nanmean([v[h] for v in vals])) if vals else None for h in (1000, 5000, 30_000, 60_000)},
                       "sum_net5": float(np.nansum([v[5000] - 4.0 for v in vals]))}
        agg["signals"] = int(len(idx))
        out["quotes"][leader] = agg
    # ---------------- H-XG-15 / 16: crossings vs the trailing 60-minute median of mid s1 (1 s grid)
    s_mid = 1e4 * (lt_ - lx)
    m60 = pl.Series(np.where(ok, s_mid, np.nan)).fill_nan(None).shift(1).rolling_median(3600, min_samples=600).to_numpy()
    s_sell = 1e4 * np.log(bt / ax)
    s_buy = 1e4 * np.log(at / bx)
    x_short = s_sell - m60
    x_long = m60 - s_buy
    x = np.fmax(x_short, x_long)
    res15 = {}
    for hurdle, nm in ((16.5, "taker_rt"), (12.25, "maker_exit")):
        net = x - hurdle
        cross = ok & np.isfinite(net) & (net > 0)
        ep = runs(cross)
        long_ep = [(a, b) for a, b in ep if (b - a) >= 2]
        long_ep21 = [(a, b) for a, b in ep if (b - a) >= 22]
        res15[nm] = {"f_d": float(sum(b - a for a, b in long_ep) / max(1, ok.sum())), "episodes": len(long_ep),
                     "f_d_21s": float(sum(b - a for a, b in long_ep21) / max(1, ok.sum())),
                     "net_median": float(np.median([np.nanmax(net[a:b]) for a, b in long_ep])) if long_ep else None,
                     "max_x": float(np.nanmax(np.where(ok, x, np.nan))) if ok.any() else None}
    out["cross"] = res15
    out["x_quantiles"] = [float(np.nanquantile(np.where(ok, x, np.nan), q)) for q in (0.5, 0.9, 0.99, 0.999)] if ok.any() else None
    # sizes (H-XG-16): requires the depth grid of both legs
    GX, GT = load_grid("XAUUSDT", day), load_grid("XAUTUSDT", day)
    out["conv"] = {}
    if GX is not None and GT is not None:
        jx = np.searchsorted(GX["sec"].to_numpy(), secs)
        jt = np.searchsorted(GT["sec"].to_numpy(), secs)
        okg = (jx < GX.height) & (jt < GT.height)
        jx, jt = np.clip(jx, 0, GX.height - 1), np.clip(jt, 0, GT.height - 1)
        okg &= (GX["sec"].to_numpy()[jx] == secs) & (GT["sec"].to_numpy()[jt] == secs)
        for S in ("1k", "5k", "20k"):
            sbT, saT = GT[f"sb{S}"].to_numpy()[jt].astype(float), GT[f"sa{S}"].to_numpy()[jt].astype(float)
            sbX, saX = GX[f"sb{S}"].to_numpy()[jx].astype(float), GX[f"sa{S}"].to_numpy()[jx].astype(float)
            sellT = s_sell - sbT - saX        # sell XAUT into its bids, buy XAU through its asks
            buyT = s_buy + saT + sbX          # buy XAUT through its asks, sell XAU into its bids
            xs = np.fmax(sellT - m60, m60 - buyT) - 16.5
            cr = ok & okg & np.isfinite(xs) & (xs > 0)
            eps = [(a, b) for a, b in runs(cr) if b - a >= 2]
            trades = []
            busy = -1
            for a, b in eps:
                i_in = a + 2  # 1.32 s after first seen -> the state at the end of second a+1 (>= 1.32 s later)
                if i_in <= busy or i_in >= len(secs) - 1:
                    continue
                short = (sellT[a] - m60[a]) >= (m60[a] - buyT[a])
                side = -1 if short else 1     # side of the s1 spread (long = long XAUT)
                if short:
                    pT_in = bt[i_in] * math.exp(-sbT[i_in] / 1e4)
                    pX_in = ax[i_in] * math.exp(saX[i_in] / 1e4)
                else:
                    pT_in = at[i_in] * math.exp(saT[i_in] / 1e4)
                    pX_in = bx[i_in] * math.exp(-sbX[i_in] / 1e4)
                if not (np.isfinite(pT_in) and np.isfinite(pX_in)):
                    continue
                m_in = m60[a]
                end = min(len(secs) - 1, i_in + 3600)
                i_out = end
                for u in range(i_in + 1, end + 1):
                    if np.isfinite(s_mid[u]) and side * (s_mid[u] - m_in) >= 0:
                        i_out = u
                        break
                # exit: maker-first at the touch with a 60 s window (quote-through on the grid), else taker at the size-S VWAP
                fees = TAKER["XAUTUSDT"] + TAKER["XAUUSDT"]
                w_end = min(len(secs) - 1, i_out + 60)
                if side > 0:   # sell XAUT at its ask, buy XAU at its bid
                    limT, limX = at[i_out], bx[i_out]
                    fT = np.nanmax(bt[i_out + 1:w_end + 1]) > limT if w_end > i_out else False
                    fX = np.nanmin(ax[i_out + 1:w_end + 1]) < limX if w_end > i_out else False
                    pT_out = limT if fT else bt[w_end] * math.exp(-sbT[w_end] / 1e4)
                    pX_out = limX if fX else ax[w_end] * math.exp(saX[w_end] / 1e4)
                else:
                    limT, limX = bt[i_out], ax[i_out]
                    fT = np.nanmin(at[i_out + 1:w_end + 1]) < limT if w_end > i_out else False
                    fX = np.nanmax(bx[i_out + 1:w_end + 1]) > limX if w_end > i_out else False
                    pT_out = limT if fT else at[w_end] * math.exp(saT[w_end] / 1e4)
                    pX_out = limX if fX else bx[w_end] * math.exp(-sbX[w_end] / 1e4)
                fees += (2.0 if fT else TAKER["XAUTUSDT"]) + (2.0 if fX else TAKER["XAUUSDT"])
                gross = side * (1e4 * math.log(pT_out / pT_in) - 1e4 * math.log(pX_out / pX_in))
                trades.append({"t": int(secs[a]), "gross": gross, "fees": fees, "net": gross - fees,
                               "hold_s": int(i_out - i_in)})
                busy = w_end
            out["conv"][S] = {"episodes": len(eps), "trades": trades,
                              "not_exec_share": float(np.mean(~np.isfinite(xs[ok & okg]))) if (ok & okg).any() else None}
    return out


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def available_days() -> list[str]:
    days = set()
    for root in (TICKS / "tob" / "XAUTUSDT", XT_HIST / "book" / "XAUTUSDT"):
        if root.exists():
            days |= {p.stem for p in root.glob("*.parquet")}
    return sorted(days)


def run(days: list[str] | None) -> int:
    days = days or available_days()
    res = []
    for d in days:
        r = analyse_day(d)
        if r is None:
            log(f"{d}: missing")
            continue
        res.append(r)
        log(f"{d} {r.get('segment')} sess {r.get('session_secs')} vecm {(r.get('vecm') or {}).get('is_mid')} cross {r.get('cross', {}).get('taker_rt')}")
    (OUT / "stage2_days.json").write_text(json.dumps(res, default=_js))
    log(f"wrote {len(res)} days")
    return 0


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    return str(o)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--days", nargs="*")
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a.days)
    return 1


if __name__ == "__main__":
    sys.exit(main())
