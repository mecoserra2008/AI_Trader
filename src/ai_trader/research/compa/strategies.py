"""COMPA strategies (block COMPA, research/hypotheses_pending/COMPA.yaml, commit 7d2be92). Each builder returns daily
net streams on its own grid; nulls follow the registered designs."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ai_trader.research.compa import core as C

RAW_EXT = C.ROOT / "data" / "raw" / "ext"


# ====================================================================================================== FVAL
def value_matrix(P: C.Panel, centre_m: int = 60, half_m: int = 6, min_frac: float = 0.75) -> np.ndarray:
    """v_i,t at month ends = log(mean raw close over [t - (c+h) months, t - (c-h) months] / raw close_t); NaN elsewhere."""
    T, K = P.R.shape
    V = np.full((T, K), np.nan)
    me = C.month_ends(P.dates, complete_only=False)
    rawm = np.where(P.has, P.raw, np.nan)
    cs = np.nancumsum(np.nan_to_num(rawm), axis=0)
    cn = np.cumsum(np.isfinite(rawm), axis=0)
    dates = P.dates
    for t in me:
        a = dates[t] - pd.DateOffset(months=centre_m + half_m)
        b = dates[t] - pd.DateOffset(months=centre_m - half_m)
        ia = dates.searchsorted(a, "left")
        ib = dates.searchsorted(b, "right") - 1
        if ia <= 0 or ib <= ia:
            continue
        n_days = ib - ia + 1
        s = cs[ib] - cs[ia - 1]
        n = cn[ib] - cn[ia - 1]
        with np.errstate(all="ignore"):
            m = np.where(n >= min_frac * n_days * 0.95, s / np.maximum(n, 1), np.nan)
            V[t] = np.log(m / P.raw[t])
        V[t, ~P.has[max(0, t - 5):t + 1].any(axis=0)] = np.nan
    return V


def momentum_matrix(P: C.Panel, look: int = 12, skip: int = 1) -> np.ndarray:
    """12-1 month return at month ends from roll-cleaned daily returns."""
    T, K = P.R.shape
    V = np.full((T, K), np.nan)
    lg = np.cumsum(np.log1p(P.R), axis=0)
    me = C.month_ends(P.dates, complete_only=False)
    for j, t in enumerate(me):
        if j - look < 0:
            continue
        a, b = me[j - look], me[j - skip]
        v = lg[b] - lg[a]
        cov = P.has[a:b + 1].mean(axis=0)
        v[cov < 0.8] = np.nan
        V[t] = v
    return V


def fval_streams(P: C.Panel) -> dict:
    me = C.month_ends(P.dates, complete_only=False)
    out = {}
    Vs = {c: value_matrix(P, c) for c in (36, 48, 60)}
    for c, V in Vs.items():
        for mode in ("rank", "tercile"):
            for pooled in (False, True):
                k = f"c{c}_{mode}_{'pooled' if pooled else 'class'}"
                out[k] = C.run_xs(P, V, me, mode, pooled)["net"]
    prim = "c60_rank_class"
    mom = C.run_xs(P, momentum_matrix(P), me, "rank", False)["net"]
    cost15 = C.run_xs(P, Vs[60], me, "rank", False, cost_mult=1.5)["net"]
    gross = C.run_xs(P, Vs[60], me, "rank", False)["gross"]
    return {"primary": out[prim], "cells": out, "mom": mom, "cost15": cost15, "gross": gross, "V": Vs[60], "me": me}


def xs_perm_null(P: C.Panel, V: np.ndarray, dec_idx: np.ndarray, n: int, seed: int = C.SEED, mode="rank",
                 pooled=False) -> np.ndarray:
    """IS Sharpe of the rule with V permuted within class at every decision (side independent of realised moves)."""
    from ai_trader.research.bookx.book import sharpe
    rng = np.random.default_rng(seed)
    isd = P.dates < C.CUT
    out = np.empty(n)
    for r in range(n):
        Vp = V.copy()
        for t in dec_idx:
            for c in np.unique(P.cls):
                ix = np.flatnonzero((P.cls == c) & np.isfinite(V[t]))
                if len(ix) > 1:
                    Vp[t, ix] = V[t, rng.permutation(ix)]
        s = C.run_xs(P, Vp, dec_idx, mode, pooled)["net"]
        s = C.trim(s[isd])
        out[r] = sharpe(s.to_numpy(), 252)
    return out


# ====================================================================================================== FXC
CCY = {"AUD": "6A", "GBP": "6B", "CAD": "6C", "EUR": "6E", "JPY": "6J", "MXN": "6M", "NZD": "6N", "CHF": "6S"}


def rates_monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    r = pd.read_parquet(RAW_EXT / "compa" / "oecd_ir3m.parquet").dropna(subset=["rate"])
    r["m"] = pd.to_datetime(r["date"]).dt.to_period("M")
    oecd = r[~r["ccy"].str.endswith("_ON")].pivot_table(index="m", columns="ccy", values="rate", aggfunc="last")
    on = r[r["ccy"].str.endswith("_ON")].copy()
    on["ccy"] = on["ccy"].str.replace("_ON", "")
    on = on.pivot_table(index="m", columns="ccy", values="rate", aggfunc="mean")    # monthly average of daily ESTR / SONIA
    return oecd, on


def carry_at(dates: pd.DatetimeIndex, dec_idx: np.ndarray, lag: int, oecd: pd.DataFrame, on: pd.DataFrame) -> pd.DataFrame:
    """x_c = i_c - i_USD for the holding period starting after each decision: OECD of (holding month - lag); for EUR / GBP
    where that OECD value is missing, the ON average of (holding month - 1), used only if that month has ended."""
    rows = []
    for t in dec_idx:
        hm = (dates[t] + pd.Timedelta(days=1)).to_period("M")
        mo = hm - lag
        row = {}
        for c in ["USD", *CCY]:
            v = oecd[c].get(mo, np.nan) if c in oecd else np.nan
            if not np.isfinite(v) and c in ("EUR", "GBP") and c in on:
                m1 = hm - 1
                if m1.end_time.normalize() <= dates[t]:
                    v = on[c].get(m1, np.nan)
            row[c] = v
        rows.append(row)
    X = pd.DataFrame(rows, index=dates[dec_idx])
    return X[list(CCY)].sub(X["USD"], axis=0)


def fxc_xs_signal(P: C.Panel, X: pd.DataFrame, dec_idx: np.ndarray, mode: str) -> np.ndarray:
    S = np.zeros((len(dec_idx), len(P.codes)))
    cols = [P.codes.index(CCY[c]) for c in X.columns]
    for j in range(len(dec_idx)):
        x = X.iloc[j].to_numpy(float)
        if np.isfinite(x).sum() < 4:
            continue
        if mode == "rank":
            w = C.rank_weights(x, "rank")
        else:
            k = int(mode[-1])
            w = np.zeros_like(x)
            m = np.isfinite(x)
            o = np.argsort(np.where(m, x, np.nan))
            o = [i for i in o if m[i]]
            w[o[-k:]] = 1.0
            w[o[:k]] = -1.0
            w = 2 * w / np.abs(w).sum()
        S[j, cols] = w
    return S


def fxc_usd_signal(P: C.Panel, X: pd.DataFrame, dec_idx: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    S = np.zeros((len(dec_idx), len(P.codes)))
    cols = np.array([P.codes.index(CCY[c]) for c in X.columns])
    for j in range(len(dec_idx)):
        x = X.iloc[j].to_numpy(float)
        m = np.isfinite(x)
        if m.sum() < 4:
            continue
        sg = np.sign(np.nanmean(x)) if signs is None else signs[j]
        S[j, cols[m]] = sg / m.sum()
    return S


def fxc_run(P: C.Panel, S: np.ndarray, dec_idx: np.ndarray, cost_mult=1.0) -> pd.DataFrame:
    Sd = C.hold(S, dec_idx, len(P.dates))
    return C.simulate(P, C.weights_from_signal(P, Sd, dec_idx), cost_mult)


def fxc_streams(P: C.Panel) -> dict:
    oecd, on = rates_monthly()
    me = C.month_ends(P.dates, complete_only=False)
    we = C.week_ends(P.dates)
    cells = {}
    for mode in ("rank", "top2", "top3"):
        for freq, dec in (("M", me), ("W", we)):
            for lag in (2, 3):
                X = carry_at(P.dates, dec, lag, oecd, on)
                cells[f"{mode}_{freq}_lag{lag}"] = fxc_run(P, fxc_xs_signal(P, X, dec, mode), dec)["net"]
    Xm = carry_at(P.dates, me, 2, oecd, on)
    usd = fxc_run(P, fxc_usd_signal(P, Xm, me), me)
    xs = fxc_run(P, fxc_xs_signal(P, Xm, me, "rank"), me)
    return {"xs": cells["rank_M_lag2"], "usd": usd["net"], "cells": cells, "X": Xm, "me": me,
            "xs_gross": xs["gross"], "usd_gross": usd["gross"],
            "xs_cost15": fxc_run(P, fxc_xs_signal(P, Xm, me, "rank"), me, 1.5)["net"],
            "usd_cost15": fxc_run(P, fxc_usd_signal(P, Xm, me), me, 1.5)["net"]}


def fxc_nulls(P: C.Panel, X: pd.DataFrame, me: np.ndarray, n: int) -> dict:
    from ai_trader.research.bookx.book import sharpe
    rng = np.random.default_rng(C.SEED)
    isd = P.dates < C.CUT
    xs, usd = np.empty(n), np.empty(n)
    for r in range(n):
        arr = X.to_numpy(dtype=float, copy=True)
        for j in range(len(arr)):
            m = np.flatnonzero(np.isfinite(arr[j]))
            arr[j, m] = arr[j, rng.permutation(m)]
        Xp = pd.DataFrame(arr, index=X.index, columns=X.columns)
        xs[r] = sharpe(C.trim(fxc_run(P, fxc_xs_signal(P, Xp, me, "rank"), me)["net"][isd]).to_numpy(), 252)
        sg = rng.choice([-1.0, 1.0], size=len(me))
        usd[r] = sharpe(C.trim(fxc_run(P, fxc_usd_signal(P, X, me, sg), me)["net"][isd]).to_numpy(), 252)
    return {"xs": xs, "usd": usd}


# ====================================================================================================== BABF
def betas(P: C.Panel, corr_years: int = 5, shrink: float = 0.6) -> np.ndarray:
    """beta at month ends vs the equal-weight class market: rho (3-day overlapping log returns, corr_years, min 3 years
    for 5y / 2 years for 3y) x sd_i / sd_m (1 year daily, min 120); beta = shrink * beta_TS + (1 - shrink)."""
    T, K = P.R.shape
    B = np.full((T, K), np.nan)
    lr = pd.DataFrame(np.where(P.has, np.log1p(P.R), np.nan), index=P.dates, columns=P.codes)
    me = C.month_ends(P.dates, complete_only=False)
    win = 252 * corr_years
    minp = 750 if corr_years >= 5 else 500
    for c in np.unique(P.cls):
        ix = np.flatnonzero(P.cls == c)
        sub = lr.iloc[:, ix]
        mkt = sub.mean(axis=1, skipna=True)
        r3 = sub.rolling(3, min_periods=3).sum()
        m3 = mkt.rolling(3, min_periods=3).sum()
        sdm = mkt.rolling(252, min_periods=120).std()
        for jj, k in enumerate(ix):
            rho = r3.iloc[:, jj].rolling(win, min_periods=minp).corr(m3)
            sdi = sub.iloc[:, jj].rolling(252, min_periods=120).std()
            bt = (rho * sdi / sdm).to_numpy()
            B[me, k] = shrink * bt[me] + (1 - shrink)
    return B


def bab_weights(P: C.Panel, B: np.ndarray, me: np.ndarray, mode: str = "rank", perm_rng=None) -> np.ndarray:
    """Month-end notional weights per class (before class vol scaling), returned as (n_me x K) and class ids."""
    W = np.zeros((len(me), len(P.codes)))
    for j, t in enumerate(me):
        b = B[t].copy()
        avail = P.has[max(0, t - 5):t + 1].any(axis=0)
        b[~avail] = np.nan
        for c in np.unique(P.cls):
            ix = np.flatnonzero((P.cls == c) & np.isfinite(b) & (b > 0))
            if len(ix) < 4:
                continue
            bb = b[ix]
            if perm_rng is not None:
                bb_rank = bb[perm_rng.permutation(len(bb))]
            else:
                bb_rank = bb
            z = C.rank_weights(-bb_rank, mode) / 2          # low beta -> positive, sum |z| = 1
            lo, hi = z > 0, z < 0
            if not lo.any() or not hi.any():
                continue
            wl = z[lo] / z[lo].sum()
            wh = -z[hi] / (-z[hi]).sum()
            bl = float((wl * bb[lo]).sum())
            bh = float((wh * bb[hi]).sum())
            W[j, ix[lo]] = wl / bl
            W[j, ix[hi]] = -wh / bh
    return W


def bab_run(P: C.Panel, B: np.ndarray, me: np.ndarray, mode="rank", perm_rng=None, cost_mult=1.0) -> pd.DataFrame:
    Wn = bab_weights(P, B, me, mode, perm_rng)
    Wd = C.hold(Wn, me, len(P.dates))
    Wp = np.vstack([np.zeros((1, Wd.shape[1])), Wd[:-1]])
    scale = np.zeros((len(me), len(P.codes)))
    for c in np.unique(P.cls):
        ix = np.flatnonzero(P.cls == c)
        g = pd.Series((Wp[:, ix] * P.R[:, ix]).sum(axis=1), index=P.dates)
        sd = g.rolling(252, min_periods=120).std()
        for j, t in enumerate(me):
            s = sd.iloc[t]
            if np.isfinite(s) and s > 0 and (np.abs(Wn[j, ix]).sum() > 0):
                scale[j, ix] = 0.01 / s
    W = C.hold(Wn * scale, me, len(P.dates))
    return C.simulate(P, W, cost_mult)


def babf_streams(P: C.Panel) -> dict:
    me = C.month_ends(P.dates, complete_only=False)
    cells = {}
    Bs = {}
    for sh in (0.6, 1.0):
        for cy in (3, 5):
            Bs[(sh, cy)] = betas(P, cy, sh)
            for mode in ("rank", "tercile"):
                cells[f"sh{sh}_c{cy}_{mode}"] = bab_run(P, Bs[(sh, cy)], me, mode)["net"]
    B = Bs[(0.6, 5)]
    r = bab_run(P, B, me, "rank")
    return {"primary": cells["sh0.6_c5_rank"], "cells": cells, "B": B, "me": me, "gross": r["gross"],
            "cost15": bab_run(P, B, me, "rank", cost_mult=1.5)["net"]}


def babf_null(P: C.Panel, B: np.ndarray, me: np.ndarray, n: int) -> np.ndarray:
    from ai_trader.research.bookx.book import sharpe
    rng = np.random.default_rng(C.SEED)
    isd = P.dates < C.CUT
    return np.array([sharpe(C.trim(bab_run(P, B, me, "rank", perm_rng=rng)["net"][isd]).to_numpy(), 252) for _ in range(n)])


# ====================================================================================================== TAUC / TME
BONDS = ["ZT", "ZF", "ZN", "ZB"]


def _term_years(s: str) -> float:
    y = re.search(r"(\d+)-Year", s)
    m = re.search(r"(\d+)-Month", s)
    return (int(y.group(1)) if y else 0) + (int(m.group(1)) / 12 if m else 0)


def auctions() -> pd.DataFrame:
    a = pd.read_parquet(RAW_EXT / "compa" / "treasury_auctions.parquet")
    a = a[a["security_type"].isin(["Note", "Bond"]) & (a["inflation_index_security"] == "No")].copy()
    a["auction_date"] = pd.to_datetime(a["auction_date"])
    a["announce"] = pd.to_datetime(a["announcemt_date"].replace("null", np.nan), errors="coerce")
    a["years"] = a["security_term"].map(_term_years)
    a["fut"] = np.select([a.years <= 3.01, a.years <= 6.01, a.years <= 11.01], ["ZT", "ZF", "ZN"], "ZB")
    a["announce"] = a["announce"].fillna(a["auction_date"] - pd.Timedelta(days=7))
    return a.sort_values("auction_date").reset_index(drop=True)


def tauc_signal(P: C.Panel, A: pd.DataFrame, pre: int = 5, post: int = 5, gate: bool = True,
                shift: np.ndarray | None = None) -> np.ndarray:
    T = len(P.dates)
    S = np.zeros((T, len(P.codes)))
    di = P.dates.searchsorted(A["auction_date"].to_numpy(), "left")
    ai = P.dates.searchsorted(A["announce"].to_numpy(), "left")
    if shift is not None:
        di = di + shift
        ai = ai + shift
    col = np.array([P.codes.index(f) for f in A["fut"]])
    for d, an, k in zip(di, ai, col):
        if d - pre - 1 < 0 or d + post - 1 >= T:
            continue
        lo = d - pre - 1
        if gate:
            lo = max(lo, an)
        if lo <= d - 2:
            S[lo:d - 1, k] -= 1.0          # closes lo..d-2 earn days lo+1..d-1
        S[d - 1:d + post - 1, k] += 1.0    # closes d-1..d+post-2 earn days d..d+post-1
    return np.clip(S, -1, 1)


def tauc_streams(P: C.Panel) -> dict:
    A = auctions()
    last = P.dates.searchsorted(A["auction_date"].max()) + 5
    end = P.dates[min(last, len(P.dates) - 1)]
    cells = {}
    for pr in (3, 5, 7):
        for po in (3, 5, 7):
            S = tauc_signal(P, A, pr, po)
            cells[f"pre{pr}_post{po}"] = C.simulate(P, C.weights_from_signal(P, S))["net"][:end]
    S = tauc_signal(P, A, 5, 5)
    W = C.weights_from_signal(P, S)
    r = C.simulate(P, W)[:end]
    # H-COMPA-15: zero the positions that earn a day inside the last 5 grid days of its month
    p = P.dates.to_period("M")
    pos_in_m = pd.Series(1, index=P.dates).groupby(p).cumcount(ascending=False).to_numpy()   # 0 = last day
    earn_last5 = np.r_[pos_in_m[1:] <= 4, False]
    S2 = S.copy()
    S2[earn_last5] = 0.0
    exme = C.simulate(P, C.weights_from_signal(P, S2))["net"][:end]
    pre_only = C.simulate(P, C.weights_from_signal(P, np.minimum(S, 0)))["net"][:end]
    post_only = C.simulate(P, C.weights_from_signal(P, np.maximum(S, 0)))["net"][:end]
    nogate = C.simulate(P, C.weights_from_signal(P, tauc_signal(P, A, 5, 5, gate=False)))["net"][:end]
    return {"primary": r["net"], "gross": r["gross"], "cells": cells, "ex_monthend": exme, "pre_only": pre_only,
            "post_only": post_only, "nogate": nogate, "A": A, "end": end,
            "cost15": C.simulate(P, W, 1.5)["net"][:end], "n_auctions": int(len(A))}


def tauc_null(P: C.Panel, A: pd.DataFrame, end, n: int) -> np.ndarray:
    rng = np.random.default_rng(C.SEED)
    isd = P.dates < C.CUT
    vals = np.r_[np.arange(-40, -9), np.arange(10, 41)]
    out = np.empty(n)
    for r in range(n):
        sh = rng.choice(vals, size=len(A))
        s = C.simulate(P, C.weights_from_signal(P, tauc_signal(P, A, 5, 5, shift=sh)))["net"][:end]
        out[r] = s[isd[:len(s)]].mean()
    return out


def tme_signal(P: C.Panel, t: int, codes: list, ends: np.ndarray | None = None) -> np.ndarray:
    T = len(P.dates)
    S = np.zeros((T, len(P.codes)))
    L = C.month_ends(P.dates, complete_only=True) if ends is None else ends
    ix = [P.codes.index(c) for c in codes]
    for e in L:
        if e - t < 0:
            continue
        S[e - t:e, ix] = 1.0 / len(ix)      # closes e-t..e-1 earn days e-t+1..e
    return S


def tme_streams(P: C.Panel) -> dict:
    cells = {}
    for t in range(1, 7):
        for nm, cd in (("basket", ["ZF", "ZN", "ZB"]), ("ZN", ["ZN"])):
            cells[f"t{t}_{nm}"] = C.simulate(P, C.weights_from_signal(P, tme_signal(P, t, cd)))["net"]
    W = C.weights_from_signal(P, tme_signal(P, 3, ["ZF", "ZN", "ZB"]))
    r = C.simulate(P, W)
    return {"primary": r["net"], "gross": r["gross"], "cells": cells, "cost15": C.simulate(P, W, 1.5)["net"]}


def tme_null(P: C.Panel, n: int) -> np.ndarray:
    rng = np.random.default_rng(C.SEED)
    isd = P.dates < C.CUT
    L = C.month_ends(P.dates, complete_only=True)
    out = np.empty(n)
    for r in range(n):
        e = L - rng.integers(5, 16, size=len(L))
        s = C.simulate(P, C.weights_from_signal(P, tme_signal(P, 3, ["ZF", "ZN", "ZB"], ends=e)))["net"]
        out[r] = s[isd].mean()
    return out


# ====================================================================================================== FOMCC
def fomc_days() -> pd.DatetimeIndex:
    import polars as pl
    e = pl.read_parquet(C.ROOT / "data" / "research" / "news" / "events" / "events.parquet").filter(pl.col("kind") == "fomc")
    d = pd.to_datetime(e["scheduled_ts"].to_list()).tz_convert("America/New_York").tz_localize(None).normalize()
    return pd.DatetimeIndex(sorted(set(d)))


def fomc_labels(dates: pd.DatetimeIndex, meet_idx: np.ndarray, b: int = 0) -> np.ndarray:
    """+1 even week / -1 odd week / 0 undefined for each grid day (the EARNING day)."""
    T = len(dates)
    lab = np.zeros(T)
    meet_idx = np.unique(meet_idx[(meet_idx >= 0) & (meet_idx < T + 60)])
    for t in range(T):
        p = meet_idx[meet_idx <= t]
        n = meet_idx[meet_idx > t]
        if len(p) == 0:
            continue
        k = t - p[-1]
        if len(n) and (n[0] - t) <= 1 + b:
            wk = 0
        else:
            wk = (k + 1 + b) // 5
        lab[t] = 1.0 if wk % 2 == 0 else -1.0
    return lab


def _meet_idx(dates: pd.DatetimeIndex, days: pd.DatetimeIndex) -> np.ndarray:
    """Grid index of each decision day; days beyond the grid get virtual indices (business-day count past the end)."""
    out = []
    for d in days:
        if d <= dates[-1]:
            out.append(dates.searchsorted(d, "left"))
        else:
            out.append(len(dates) - 1 + len(pd.bdate_range(dates[-1], d)) - 1)
    return np.array(out)


def ivv_panel() -> C.Panel:
    d = pd.read_parquet(RAW_EXT / "intake1" / "IVV_1d.parquet")
    d["ts"] = pd.to_datetime(d["ts"]).dt.tz_localize(None).dt.normalize()
    d = d.set_index("ts").sort_index()
    r = d["adj_close"].pct_change().fillna(0.0).to_numpy()
    sig = pd.Series(r).ewm(span=60, min_periods=40).std().to_numpy()
    T = len(d)
    return C.Panel(d.index, ["IVV"], np.array(["Equity"]), r[:, None], np.ones((T, 1), bool), d["close"].to_numpy()[:, None],
                   sig[:, None], np.full((T, 1), 2e-4), np.zeros((T, 1), bool))


def fomcc_stream(P: C.Panel, code: str, b: int = 0, days: pd.DatetimeIndex | None = None, shift=None,
                 cost_mult=1.0, even_only=False) -> pd.DataFrame:
    days = fomc_days() if days is None else days
    Q = C.sub(P, [code]) if code in P.codes and len(P.codes) > 1 else P
    mi = _meet_idx(Q.dates, days)
    if shift is not None:
        mi = mi + shift
    lab = fomc_labels(Q.dates, np.sort(mi), b)
    if even_only:
        lab = np.maximum(lab, 0.0)
    S = np.r_[lab[1:], 0.0][:, None]          # decided at close t for the earning day t+1
    first = Q.dates.searchsorted(days.min()) - 2
    S[:max(first, 0)] = 0.0
    W = C.weights_from_signal(Q, S)
    return C.simulate(Q, W, cost_mult).iloc[max(first, 0):]


def fomcc_streams(P: C.Panel) -> dict:
    Pes = C.sub(P, ["ES"])
    Pnq = C.sub(P, ["NQ"])
    Piv = ivv_panel()
    cells = {}
    for b in (-1, 0, 1):
        for nm, Q in (("ES", Pes), ("NQ", Pnq), ("IVV", Piv)):
            cells[f"b{b}_{nm}"] = fomcc_stream(Q, Q.codes[0], b)["net"]
    r = fomcc_stream(Pes, "ES", 0)
    even = fomcc_stream(Pes, "ES", 0, even_only=True)["net"]
    first = r.index[0]
    bh = C.simulate(Pes, C.weights_from_signal(Pes, np.ones((len(Pes.dates), 1))))["net"][first:]
    return {"primary": r["net"], "gross": r["gross"], "cells": cells, "even_only": even, "bh": bh, "P": Pes,
            "cost15": fomcc_stream(Pes, "ES", 0, cost_mult=1.5)["net"]}


def fomcc_null(Pes: C.Panel, n: int) -> np.ndarray:
    rng = np.random.default_rng(C.SEED)
    days = fomc_days()
    vals = np.r_[np.arange(-15, -2), np.arange(3, 16)]
    out = np.empty(n)
    for r in range(n):
        s = fomcc_stream(Pes, "ES", 0, days=days, shift=rng.choice(vals, size=len(days)))["net"]
        out[r] = s[s.index < C.CUT].mean()
    return out


# ====================================================================================================== DYNT
def monthly_returns(P: C.Panel) -> tuple[np.ndarray, np.ndarray]:
    me = C.month_ends(P.dates, complete_only=False)
    lg = np.cumsum(np.log1p(P.R), axis=0)
    Rm = np.full((len(me), P.R.shape[1]), np.nan)
    for j in range(1, len(me)):
        a, b = me[j - 1], me[j]
        cov = P.has[a + 1:b + 1].mean(axis=0)
        v = np.expm1(lg[b] - lg[a])
        v[cov < 0.5] = np.nan
        Rm[j] = v
    return Rm, me


def _mix(r: np.ndarray, st: np.ndarray) -> tuple[float, float] | None:
    """GHM Appendix C eqs. (8)-(10) on past monthly returns r with states st (0 Bu, 1 Co, 2 Be, 3 Re)."""
    m = np.isfinite(r)
    r, st = r[m], st[m]
    n = {s: int((st == s).sum()) for s in range(4)}
    if n[1] < 12 or n[3] < 12 or n[0] + n[2] == 0:
        return None
    avg = lambda s: r[st == s].mean() if n[s] else 0.0
    avg2 = lambda s: (r[st == s] ** 2).mean() if n[s] else np.nan
    bb = (st == 0) | (st == 2)
    a2bb = (r[bb] ** 2).mean()
    fbu = n[0] / (n[0] + n[2])
    fbe = n[2] / (n[0] + n[2])
    Cc = fbu * avg(0) / a2bb - fbe * avg(2) / a2bb
    if not np.isfinite(Cc) or Cc <= 0:
        return 0.5, 0.5
    aco = 0.5 * (1 - avg(1) / avg2(1) / Cc)
    are = 0.5 * (1 + avg(3) / avg2(3) / Cc)
    return float(np.clip(aco, 0, 1)), float(np.clip(are, 0, 1))


def dynt_positions(P: C.Panel, Rm: np.ndarray, me: np.ndarray, fast: int = 2, slow: int = 12, every: int = 30,
                   rng=None) -> tuple[np.ndarray, np.ndarray]:
    """Month-row positions (n_me x K) decided at me[j] for month j+1: dynamic and static, on the same asset-months."""
    J, K = Rm.shape
    lg = np.log1p(np.nan_to_num(Rm))
    cum = np.cumsum(lg, axis=0)
    dyn = np.zeros((J, K))
    sta = np.zeros((J, K))
    states = np.full((J, K), -1)
    for j in range(slow, J):
        s_slow = cum[j] - cum[j - slow]
        s_fast = cum[j] - cum[j - fast]
        okk = np.isfinite(Rm[j - slow + 1:j + 1]).mean(axis=0) >= 0.8
        sl = np.where(s_slow >= 0, 1, -1)
        fa = np.where(s_fast >= 0, 1, -1)
        st = np.where(sl > 0, np.where(fa > 0, 0, 1), np.where(fa < 0, 2, 3))
        states[j] = np.where(okk, st, -1)
    # the state decided at me[j] applies to month j+1's return Rm[j+1]
    params = {}
    for k in range(K):
        a_cur, last_est = None, None
        for j in range(slow, J - 1):
            if states[j, k] < 0:
                continue
            if last_est is None or (j - last_est) >= every:
                # months strictly before j (embargo one month): state at row i applies to Rm[i+1]; use i+1 <= j-1
                ii = np.arange(slow, j - 1)
                ii = ii[states[ii, k] >= 0]
                est = _mix(Rm[ii + 1, k], states[ii, k]) if len(ii) else None
                if est is not None:
                    if rng is not None:
                        est = (float(rng.uniform()), float(rng.uniform()))
                    a_cur, last_est = est, j
            if a_cur is None:
                continue
            st = states[j, k]
            aco, are = a_cur
            sta_p = 1.0 if st in (0, 1) else -1.0
            dyn_p = {0: 1.0, 2: -1.0, 1: 1 - 2 * aco, 3: 2 * are - 1}[st]
            dyn[j, k] = dyn_p
            sta[j, k] = sta_p
            params[(k, j)] = a_cur
    return dyn, sta


def dynt_weights(P: C.Panel, pos: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Equal within class, equal across active classes, per month row."""
    S = np.zeros_like(pos)
    for j in range(pos.shape[0]):
        act = active[j]
        cls_act = [c for c in np.unique(P.cls) if (act & (P.cls == c)).any()]
        for c in cls_act:
            ix = np.flatnonzero(act & (P.cls == c))
            S[j, ix] = pos[j, ix] / len(ix) / len(cls_act)
    return S


def dynt_run(P: C.Panel, Rm, me, fast=2, slow=12, every=30, rng=None, cost_mult=1.0) -> dict:
    dyn, sta = dynt_positions(P, Rm, me, fast, slow, every, rng)
    active = sta != 0
    out = {}
    for nm, pos in (("dyn", dyn), ("sta", sta)):
        S = dynt_weights(P, pos, active)
        Sd = C.hold(S, me, len(P.dates))
        out[nm] = C.simulate(P, C.weights_from_signal(P, Sd, me), cost_mult)
    return out


def dynt_streams(P: C.Panel) -> dict:
    Rm, me = monthly_returns(P)
    base = dynt_run(P, Rm, me)
    cells = {}
    for f in (1, 2, 3):
        for s in (9, 12):
            for ev in (1, 30):
                r = dynt_run(P, Rm, me, f, s, ev)
                cells[f"f{f}_s{s}_e{ev}"] = r["dyn"]["net"] - r["sta"]["net"]
    c15 = dynt_run(P, Rm, me, cost_mult=1.5)
    return {"dyn": base["dyn"]["net"], "sta": base["sta"]["net"], "diff": base["dyn"]["net"] - base["sta"]["net"],
            "dyn_gross": base["dyn"]["gross"], "cells": cells, "Rm": Rm, "me": me,
            "dyn_cost15": c15["dyn"]["net"], "turnover_dyn": float(base["dyn"]["cost"].mean()),
            "turnover_sta": float(base["sta"]["cost"].mean())}


def dynt_null(P: C.Panel, Rm, me, n: int) -> np.ndarray:
    from ai_trader.research.bookx.book import sharpe
    rng = np.random.default_rng(C.SEED)
    isd = P.dates < C.CUT
    out = np.empty(n)
    for r in range(n):
        x = dynt_run(P, Rm, me, rng=rng)
        d, s = C.trim(x["dyn"]["net"][isd]), C.trim(x["sta"]["net"][isd])
        out[r] = sharpe(d.to_numpy(), 252) - sharpe(s.reindex(d.index).fillna(0).to_numpy(), 252)
    return out
