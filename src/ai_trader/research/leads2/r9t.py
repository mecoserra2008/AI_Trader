"""H-L2-R9T (block LEADS2, Arm T): after a daily v0 cell R9 (down x high vol) state on the futures panel, unambiguous
first-passage exits of the symmetric pairs are down-first in more than half of cases (exit-weighted, date clusters).

The lead (H-FPT-8, UNTESTED-2) came from 23 Bybit perps on 1h bars. This arm uses a different asset class with its own crash
days: the 46-market TRENDSR / V11 futures panel (yfinance continuous futures and cash-index proxies) minus the two CME
crypto futures (BTC, ETH), whose crash days are the crypto common shocks that produced the lead.

Definitions (registered in research/hypotheses_pending/LEADS2.yaml; mapped from the crypto v0 definition):
  - Daily bars: trendsr.data.load_px (weekday sessions, close > 0), from 2000-01-01. Roll days from trendsr.data.roll_frame
    (mode 'cal', the registered TRENDSR roll rule). Adjusted log return r_i = log C_i - ref_i with ref_i = log C_{i-1}, or
    log O_i on a roll day (the roll gap removed, as roll_frame's r_cc). COTRISK's validity rule (cotrisk.data.valid_returns:
    gap > 7 calendar days, one-day glitch pairs) sets r_i to missing.
  - v0 cell: ai_trader.research.regimes.label(frame, bar_hours=24) on close = exp(cumsum r) and sigma_next = the frame
    module's EWMA (lambda 0.94, warm-up 30) of r (missing returns skipped). With bar_hours = 24 the settings' clock-time
    horizons map to k = 1, 3, 10 sessions and the 4,320 h vol window to 180 sessions; confirm_bars = 3 bars.
  - Origin = close of session t with cell(t) = R9; c0 = A_t (adjusted log price). Barrier scale sig_h = sigma_next_t sqrt(h).
  - Path over sessions t+1 .. t+h: U_j = max_{i<=j} (A_{i-1} - A_t + log H_i - ref_i), D_j likewise with lows; a session
    with a missing return, H <= L or non-finite prices makes the rest of the path unknown (FPT convention).
  - Pairs k in {1, 1.5, 2}, h in {1, 5} sessions; outcome codes from fpt.targets.pair_outcome (1 up first, 2 down first,
    3 same-session ambiguous, 0 neither, -1 unknown). Ambiguous rows are excluded (OHLC convention as a sensitivity).
  - Statistic: per calendar date d (all markets, all pairs): x_d = (down-first) - (up-first) exits; mean x_d > 0 <=> pooled
    down share > 1/2. Newey-West t (lag 10 dates), one-sided.
"""

from __future__ import annotations

import gc
import json
import sys

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.leads2 import common as C

HID = "H-L2-R9T"
EXCLUDE = ("BTC", "ETH")
START = pd.Timestamp("2000-01-01")
IS_FIRST = pd.Timestamp("2000-09-01")
IS_LAST = pd.Timestamp("2026-06-30")
HO_FIRST = pd.Timestamp("2026-07-01")
KS = (1.0, 1.5, 2.0)
HS = (1, 5)
LAM = 0.94
WARMUP = 30
NW_LAG = 10
R9 = "R9"


def codes() -> list[str]:
    """The 46-market V11 panel (trendsr futures_frames 'cal', tiers F and S, >= 300 rows) minus BTC and ETH."""
    from ai_trader.research.trendsr import data as D

    out = []
    for code, (tk, _cls, tier, *_r) in D.UNIVERSE.items():
        if tk is None or tier not in "FS" or code in EXCLUDE:
            continue
        f = D.load_px(tk)
        if f is None or len(f[f.index >= START]) < 300:
            continue
        out.append(code)
    return out


def market(code: str) -> pd.DataFrame | None:
    """Daily frame with raw OHLC, roll flag, ref, adjusted log return r (validity rule applied) and validity flags."""
    from ai_trader.research.cotrisk.data import valid_returns
    from ai_trader.research.trendsr import data as D

    tk = D.UNIVERSE[code][0]
    px = D.load_px(tk)
    rf = D.roll_frame(code, mode="cal")
    if px is None or rf is None:
        return None
    px = px[px.index >= START]
    rf = rf.reindex(px.index)
    o = rf["open"].astype(float)           # roll_frame's open: bad opens replaced by the close
    c = px["close"].astype(float)
    h = px["high"].astype(float)
    lo = px["low"].astype(float)
    roll = rf["roll"].fillna(False).astype(bool).to_numpy()
    lc_prev = np.log(c.shift(1)).to_numpy()
    ref = np.where(roll, np.log(o.to_numpy()), lc_prev)
    r = np.log(c.to_numpy()) - ref
    r[0] = np.nan
    rs, _n = valid_returns(pd.Series(r, index=px.index))
    r = rs.to_numpy()
    with np.errstate(all="ignore"):
        hi_rel = np.log(h.to_numpy()) - ref
        lo_rel = np.log(lo.to_numpy()) - ref
    ok_rng = np.isfinite(hi_rel) & np.isfinite(lo_rel) & (h.to_numpy() > lo.to_numpy())
    day_ok = np.isfinite(r) & ok_rng
    df = pd.DataFrame({"open": o.to_numpy(), "high": h.to_numpy(), "low": lo.to_numpy(), "close": c.to_numpy(), "roll": roll,
                       "r": r, "hi_rel": hi_rel, "lo_rel": lo_rel, "day_ok": day_ok}, index=px.index)
    return df


def sigma_next(r: np.ndarray) -> np.ndarray:
    """EWMA (lambda 0.94) forecast for the next session known at the close of t; missing returns are skipped."""
    from ai_trader.features.transforms import ewma_sigma_ahead

    sp = ewma_sigma_ahead(r, lam=LAM, warmup=max(1, min(WARMUP, len(r) - 1)))
    rr = np.where(np.isfinite(r), r, np.nan)
    sn = np.where(np.isfinite(rr), np.sqrt(LAM * sp**2 + (1 - LAM) * np.nan_to_num(rr) ** 2), sp)
    return sn


def cells(df: pd.DataFrame) -> np.ndarray:
    """v0 cell per session (string or None), regimes.label with bar_hours = 24 on the adjusted price index."""
    from ai_trader.research.regimes import label

    r0 = np.nan_to_num(df["r"].to_numpy())
    A = np.cumsum(r0)
    sn = sigma_next(df["r"].to_numpy())
    f = pl.DataFrame({"close": np.exp(A - A[0]), "sigma_next": sn})
    lab = label(f, bar_hours=24.0)
    return np.array(lab["cell"].to_list(), dtype=object), A, sn


def paths(df: pd.DataFrame, A: np.ndarray, rows: np.ndarray, hmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """U, D (n_rows, hmax) running extremes relative to A_t, NaN after the first invalid session; upbars bitmask."""
    n = len(df)
    hi_rel, lo_rel, ok = df["hi_rel"].to_numpy(), df["lo_rel"].to_numpy(), df["day_ok"].to_numpy()
    up_day = (df["close"].to_numpy() >= df["open"].to_numpy())
    U = np.full((len(rows), hmax), np.nan)
    D = np.full((len(rows), hmax), np.nan)
    upb = np.zeros(len(rows), dtype=np.int64)
    cu = np.full(len(rows), -np.inf)
    cd = np.full(len(rows), np.inf)
    alive = np.ones(len(rows), bool)
    for j in range(1, hmax + 1):
        g = rows + j
        inside = g < n
        gi = np.minimum(g, n - 1)
        okj = inside & ok[gi] & alive
        base = A[np.minimum(g - 1, n - 1)] - A[rows]
        up = base + hi_rel[gi]
        dn = base + lo_rel[gi]
        cu = np.where(okj, np.maximum(cu, up), np.nan)
        cd = np.where(okj, np.minimum(cd, dn), np.nan)
        alive &= okj
        U[:, j - 1] = cu
        D[:, j - 1] = cd
        upb |= (up_day[gi] & inside).astype(np.int64) << (j - 1)
    return U, D, upb


def market_rows(code: str) -> pd.DataFrame | None:
    """Per R9 origin and pair: outcome code and OHLC-convention code; dates of origin and of session t + h."""
    from ai_trader.research.fpt import targets as TG

    df = market(code)
    if df is None or len(df) < 300:
        return None
    cell, A, sn = cells(df)
    rows = np.flatnonzero((cell == R9) & np.isfinite(sn) & (sn > 0))
    if not len(rows):
        return None
    hmax = max(HS)
    U, D, upb = paths(df, A, rows, hmax)
    dates = df.index.to_numpy()
    n = len(df)
    out = []
    for h in HS:
        end_i = rows + h
        end_date = np.where(end_i < n, dates[np.minimum(end_i, n - 1)], np.datetime64("NaT"))
        sig = sn[rows] * np.sqrt(h)
        for k in KS:
            o, fu, fd = TG.pair_outcome(U, D, sig, k, h)
            oc = np.where(o == 3, TG.ohlc_order(upb, np.maximum(fu, 1)), o)
            out.append(pd.DataFrame({"code": code, "date": dates[rows], "end": end_date, "k": k, "h": h, "o": o, "oc": oc}))
    return pd.concat(out, ignore_index=True)


def segment_of(R: pd.DataFrame) -> np.ndarray:
    d, e = R["date"], R["end"]
    seg = np.full(len(R), "", dtype=object)
    seg[((d >= IS_FIRST) & e.notna() & (e <= IS_LAST)).to_numpy()] = "llm_in_sample"
    seg[((d >= HO_FIRST) & e.notna()).to_numpy()] = "clean_holdout"
    return seg


def build(save: bool = True) -> pd.DataFrame:
    parts = []
    for code in codes():
        x = market_rows(code)
        if x is not None:
            parts.append(x)
        gc.collect()
    R = pd.concat(parts, ignore_index=True)
    R["seg"] = segment_of(R)
    if save:
        R.to_parquet(C.guard(C.OUT / "r9t_rows.parquet"), index=False)
    return R


def state_rows() -> pd.DataFrame:
    """R9 origin dates and the date of session t + 1 per market: cells only, no path or outcome is computed."""
    parts = []
    for code in codes():
        df = market(code)
        if df is None or len(df) < 300:
            continue
        cell, _A, sn = cells(df)
        rows = np.flatnonzero((cell == R9) & np.isfinite(sn) & (sn > 0))
        dates = df.index.to_numpy()
        e = np.where(rows + 1 < len(df), dates[np.minimum(rows + 1, len(df) - 1)], np.datetime64("NaT"))
        parts.append(pd.DataFrame({"code": code, "date": dates[rows], "end": e, "k": 1.0, "h": 1}))
    R = pd.concat(parts, ignore_index=True)
    R["seg"] = segment_of(R)
    return R


def count_states(R: pd.DataFrame | None = None) -> dict:
    """Pre-registration availability: R9 origins and R9 dates per segment (conditioning states only; no outcome is read)."""
    R = R if R is not None else state_rows()
    one = R[(R["k"] == 1.0) & (R["h"] == 1)]
    res = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        s = one[one["seg"] == seg]
        res[seg] = {"origins": int(len(s)), "dates": int(s["date"].nunique()), "markets": int(s["code"].nunique()),
                    "first": str(s["date"].min())[:10] if len(s) else None, "last": str(s["date"].max())[:10] if len(s) else None}
    res["markets"] = int(R["code"].nunique())
    return res


def daily(R: pd.DataFrame, col: str = "o") -> dict:
    """Exit-weighted test: x_d = down - up over all exits dated d; NW t (lag 10); pooled down share; per pair shares."""
    c = R[col].to_numpy()
    up = (c == 1).astype(float)
    dn = (c == 2).astype(float)
    g = pd.DataFrame({"date": R["date"].to_numpy(), "u": up, "d": dn}).groupby("date")[["u", "d"]].sum()
    g = g[(g["u"] + g["d"]) > 0].sort_index()
    x = (g["d"] - g["u"]).to_numpy()
    t = C.nw_t(x, NW_LAG)
    U, Dn = int(up.sum()), int(dn.sum())
    per = {}
    for (k, h), s in R.groupby(["k", "h"]):
        cc = s[col].to_numpy()
        u, d = int((cc == 1).sum()), int((cc == 2).sum())
        per[f"k{k:g}_h{h}"] = {"up": u, "down": d, "down_share": d / (u + d) if u + d else None}
    share_day = ((g["d"] - g["u"]) / (g["u"] + g["d"])).to_numpy()
    return {**t, "dates": int(len(g)), "exits": U + Dn, "up": U, "down": Dn, "down_share": Dn / (U + Dn) if U + Dn else None,
            "per_pair": per, "per_day_mean_share_diff": C.nw_t(share_day, NW_LAG),
            "codes": {str(v): int((c == v).sum()) for v in (-1, 0, 1, 2, 3)}}


def run() -> dict:
    R = build()
    res = {"states": count_states(R)}
    for seg in ("llm_in_sample", "clean_holdout"):
        S = R[R["seg"] == seg]
        main = daily(S, "o")
        res[seg] = {"main": main, "ohlc_sensitivity": daily(S, "oc"),
                    "by_class": {}, "drop_top_date": None}
        # sensitivities (descriptive): by asset class; without the largest-exit date; h = 1 and h = 5 separately
        from ai_trader.research.trendsr import data as D

        cls = {k: v[1] for k, v in D.UNIVERSE.items()}
        S2 = S.assign(cls=S["code"].map(cls))
        res[seg]["by_class"] = {k: {kk: v[kk] for kk in ("mean", "t", "dates", "exits", "down_share")} for k, v in
                                ((c_, daily(s_, "o")) for c_, s_ in S2.groupby("cls"))}
        res[seg]["by_h"] = {f"h{h}": {kk: v[kk] for kk in ("mean", "t", "p_gt", "dates", "exits", "down_share")} for h, v in
                            ((h_, daily(s_, "o")) for h_, s_ in S.groupby("h"))}
        g = S[S["o"].isin([1, 2])].groupby("date").size()
        if len(g):
            top = g.idxmax()
            res[seg]["drop_top_date"] = {"date": str(top)[:10], "exits_on_it": int(g.max()),
                                         **{kk: v for kk, v in daily(S[S["date"] != top], "o").items() if kk in ("mean", "t", "p_gt", "down_share")}}
    C.save("r9t.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "count"
    if cmd == "count":
        print(json.dumps(C.jsonable(count_states()), indent=1))
    elif cmd == "run":
        r = run()
        print(json.dumps(C.jsonable({k: (v if k == "states" else {kk: {a: b for a, b in vv.items() if a not in ("per_pair",)}
                                                                         if isinstance(vv, dict) else vv for kk, vv in v.items()})
                                     for k, v in r.items()}), indent=1, default=str)[:6000])
